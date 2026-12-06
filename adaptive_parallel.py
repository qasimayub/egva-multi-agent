"""Test conditional reservations and measure fresh end-to-end crop inference."""

import argparse
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
from math import prod
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from allocation import crop_evidence_scores, evidence_answer, make_grid, unresolved_evidence
from conditional_reservations import forecast_paths, reserve_backups
from decentralized_reservations import CENTRALIZED, DECENTRALIZED, coordinate
from multi_agent import POLICIES, accepted_evidence, inspect_reservations, team_trial
from single_agent import ROOT, audit_inspections, ground_truth, images_and_questions, route_crops, score_budgets
from team_allocation import allocate
from vision import CLIP_REVISION, ClipRouter, Qwen, atomic_json

BASE_METHODS = ("sequential", "fixed_batch", "speculative_greedy", "conditional_batch")
COORDINATED = (*CENTRALIZED, *DECENTRALIZED)
METHODS = (*BASE_METHODS, *COORDINATED)


def preferred_crop(vectors, cost):
    if not vectors:
        return None
    means = {crop: sum(scores) / len(scores) for crop, scores in vectors.items()}
    best = min(means, key=lambda crop: (-means[crop], crop))
    return best if means[best] > cost else None


def continuation_values(priors, primary, available, unresolved, cost):
    """Weight the best follow-up action for each hypothetical evidence outcome."""
    after = [tile for tile in available if tile.id != primary]
    weights = [
        0.9 * priors[primary][index] / max(vector[index] for vector in priors.values())
        for index in unresolved
    ]
    values = defaultdict(float)
    for found in product((False, True), repeat=len(unresolved)):
        weight = prod(p if status else 1 - p for p, status in zip(weights, found, strict=True))
        remaining = [index for index, status in zip(unresolved, found, strict=True) if not status]
        vectors = crop_evidence_scores(priors, after, [], remaining)
        candidate = preferred_crop(vectors, cost)
        if candidate is not None:
            values[candidate] += weight
    return dict(values)


def speculative_trial(model, pool, image, question, crops, priors, method, config, workers=2, *, read_state=None):
    cost = config.cost * 16 / len(crops)
    by_id = {crop.id: crop for crop in crops}
    available = list(crops)
    buffer = {}
    history = []
    calls = []
    rounds = []
    decisions = []
    answer = None
    policy = POLICIES["egva_shared"]
    if read_state is None:
        def read_state(history):
            accepted = accepted_evidence(history, question, priors, policy)
            answer, _ = evidence_answer(question["kind"], accepted, question["choices"])
            return accepted, answer, unresolved_evidence(question["kind"], accepted, question["choices"])
    while available:
        accepted, answer, unresolved = read_state(history)
        if answer is not None:
            break
        vectors = crop_evidence_scores(priors, available, accepted, unresolved)
        primary = preferred_crop(vectors, cost)
        if primary is None:
            break
        if primary in buffer:
            result, call = buffer.pop(primary)
            history.append(result)
            call["commit_index"] = len(history)
            available.remove(by_id[primary])
            continue
        if len(calls) == config.budget:
            break
        reservations = [(0, by_id[primary])]
        expected_use = {}
        backup_gains = []
        path_count = None
        coordination = None
        if method != "sequential" and config.budget - len(calls) >= 2:
            if method in COORDINATED or (method == "conditional_batch" and (workers > 2 or config.prefix_planning)):
                planning_start = perf_counter()
                remaining = config.budget - len(calls) - 1
                slots = min(workers - 1, remaining)
                horizon = slots + len(buffer) if workers > 2 or config.prefix_planning else 1
                depth = min(len(available) - 1, horizon)
                paths = forecast_paths(priors, primary, available, unresolved, cost, depth, preferred_crop)
                path_count = len(paths)
                forecast_s = perf_counter() - planning_start
                audit = getattr(config, "coordination_audit", False)
                if method in COORDINATED or audit:
                    chosen, coordination = coordinate(
                        paths, buffer, slots, config.minimum_use, method,
                        communication=config.peer_communication, proposals=config.blll_proposals,
                        beta=config.blll_beta, seed=config.coordination_seed + 1009 * question["id"] + len(rounds),
                        measure_optimum=audit,
                    )
                    coordination["forecast_s"] = forecast_s
                    coordination["planning_s"] = forecast_s + coordination["coordination_s"]
                    reservations.extend((slot, by_id[tile]) for slot, tile in enumerate(chosen, 1) if tile is not None)
                else:
                    backup_gains = reserve_backups(paths, buffer, slots, config.minimum_use)
                    reservations.extend((slot, by_id[tile]) for slot, (tile, _) in enumerate(backup_gains, 1))
            elif method == "conditional_batch":
                expected_use = continuation_values(priors, primary, available, unresolved, cost)
                eligible = {crop: score for crop, score in expected_use.items() if crop not in buffer}
                best = min(eligible, key=lambda crop: (-eligible[crop], crop), default=None)
                backup = best if best is not None and eligible[best] >= config.minimum_use else None
                if backup is not None:
                    reservations.append((1, by_id[backup]))
            else:
                # Reserve the ordinary marginal-coverage choice for the second worker.
                candidates = {tile: scores for tile, scores in vectors.items() if tile not in buffer}
                choices, _ = allocate([candidates, candidates], [0, 1], cost)
                backup = choices[1]
                if backup is not None:
                    reservations.append((1, by_id[backup]))

        output, seconds = inspect_reservations(pool, model, image, question, reservations, config.image_edge)
        rounds.append({"round": len(rounds) + 1, "reservations": [tile.id for _, tile in reservations],
                       "dispatch_wall_s": seconds, "fresh_requests": sum(not item[4] for item in output)})
        decisions.append({"unresolved": unresolved, "primary": primary, "continuation_values": expected_use,
                          "backup_gains": backup_gains, "forecast_paths": path_count})
        if coordination is not None:
            decisions[-1]["coordination"] = coordination
        for slot, tile, observations, response, cached, request_seconds in output:
            record = {
                "kind": "inspect", "agent": slot, "round": len(rounds), "crop": tile.id, "box": tile.box.xyxy,
                "observations": [asdict(item) for item in observations], "response": response,
                "cache_hit": cached, "request_wall_s": request_seconds, "before_inspection": len(calls) + 1,
                "commit_index": None,
            }
            calls.append(record)
            buffer[tile.id] = ((tile, observations), record)
    _, answer, _ = read_state(history)
    return history, calls, rounds, answer, decisions


def run_method(model, pool, image, question, crops, priors, method, config, workers=2):
    if method == "fixed_batch":
        history, calls, rounds, answer, _ = team_trial(
            model, pool, image, question, crops, priors, POLICIES["egva_shared"], 2, config.budget // 2, config,
        )
        for index, call in enumerate(calls, 1):
            call["commit_index"] = index
        return history, calls, rounds, answer, []
    return speculative_trial(model, pool, image, question, crops, priors, method, config, workers)


def warm_model(model, image, question, image_edge):
    body = json.dumps({"model": model.model, "keep_alive": 0}).encode()
    request = Request(model.host + "/api/generate", body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        response.read()
    crop = make_grid(*image.size, 6, 0.25)[0]
    model.inspect(image, question, crop, image_edge=image_edge)


def run(config):
    examples = list(images_and_questions(config.split, config.ids, config.fetch))
    if not examples:
        raise ValueError("No images match the requested split and IDs.")
    if config.fresh:
        warm_question, warm_image = next(images_and_questions("dev", {10}, config.fetch))
    gold = json.loads((ROOT / "data/oracle.json").read_text())
    router = ClipRouter(config.clip_dir, config.clip_device)
    model = Qwen(config.host, None if config.fresh else ROOT / ".cache/observations")
    report = {"config": {
        "split": config.split, "fresh": config.fresh, "budget": config.budget, "methods": config.methods,
        "workers": config.workers, "prefix_planning": config.prefix_planning,
        "minimum_use": config.minimum_use, "clip_revision": CLIP_REVISION, "model": model.model,
        "model_digest": model.digest, "cost_at_4x4": config.cost, "image_edge": config.image_edge,
        "peer_communication": config.peer_communication, "blll_proposals": config.blll_proposals,
        "blll_beta": config.blll_beta, "coordination_seed": config.coordination_seed,
        "coordination_audit": config.coordination_audit,
    }, "results": []}
    arms = [(method, width) for method in config.methods
            for width in (config.workers if method in ("conditional_batch", *COORDINATED)
                          else [1 if method == "sequential" else 2])]
    with ThreadPoolExecutor(max_workers=max(width for _, width in arms)) as pool:
        for index, (question, image) in enumerate(examples):
            crops = make_grid(*image.size, 6, 0.25)
            if config.fresh:
                priors, _, routing_s = router.route(image, crops, question["evidence"], 0.05)
            else:
                routes = route_crops(router, question, image, crops, 6, 0.25, 0.05, config.clip_device)
                priors, routing_s = routes["priors"], routes["seconds"]
            # Rotate the method measured first to limit order bias.
            offset = index % len(arms)
            methods = arms[offset:] + arms[:offset]
            expected, boxes = ground_truth(question, gold)
            for method, workers in methods:
                if config.fresh:
                    warm_model(model, warm_image, warm_question, config.image_edge)
                start = perf_counter()
                history, calls, rounds, answer, decisions = run_method(
                    model, pool, image, question, crops, priors, method, config, workers,
                )
                wall_s = perf_counter() - start
                accepted = accepted_evidence(history, question, priors, POLICIES["egva_shared"])
                metrics = score_budgets(
                    question, accepted, calls, answer, expected, boxes, routing_s, config.budget,
                )[str(config.budget)]
                metrics.pop("estimated_warm_seconds")
                if metrics["answer"] != answer:
                    raise RuntimeError("Scored answer disagreed with the inspection loop.")
                committed = [dict(call) for call in calls if call["commit_index"] is not None]
                committed.sort(key=lambda call: call["commit_index"])
                audit_inspections(history, committed, boxes)
                result = {
                    "id": question["id"], "method": method, "workers": workers, "expected": expected, "outcome": metrics,
                    "end_to_end_wall_s": wall_s + routing_s if config.fresh else None,
                    "routing_wall_s": routing_s, "rounds": rounds, "decisions": decisions,
                    "executed": calls, "committed": committed,
                    "unused_crops": len(calls) - len(history),
                }
                report["results"].append(result)
                print(f"#{question['id']} {method:20} workers={workers} grounded={metrics['grounded_correct']} "
                      f"calls={len(calls)} unused={result['unused_crops']} "
                      f"time={result['end_to_end_wall_s']}", flush=True)
                atomic_json(config.output, report)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=list(BASE_METHODS))
    parser.add_argument("--budget", type=int, default=6)
    parser.add_argument("--minimum-use", type=float, default=0.25)
    parser.add_argument("--workers", nargs="+", type=int, choices=range(2, 6), default=[2],
                        help="Maximum parallel workers for each conditional comparison.")
    parser.add_argument("--prefix-planning", action="store_true",
                        help="Use the wider worker planner for a matched two-worker control.")
    parser.add_argument("--peer-communication", choices=("dependency", "broadcast"), default="dependency")
    parser.add_argument("--blll-proposals", type=int, default=256)
    parser.add_argument("--blll-beta", type=float, default=12.0)
    parser.add_argument("--coordination-seed", type=int, default=0)
    parser.add_argument("--coordination-audit", action="store_true",
                        help="Compute an exact reservation optimum for reporting after planning.")
    parser.add_argument("--cost", type=float, default=0.015)
    parser.add_argument("--image-edge", type=int, default=640)
    parser.add_argument("--bonus", type=float, default=0.10)
    parser.add_argument("--split", choices=("pilot", "holdout", "clip_screened"), default="pilot")
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--host", default="http://127.0.0.1:11446")
    parser.add_argument("--clip-dir", type=Path)
    parser.add_argument("--clip-device", default="cpu")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    config = parser.parse_args()
    if config.budget < 2 or config.budget % 2 or not 0 <= config.minimum_use <= 1 or not 0 <= config.cost <= 1:
        parser.error("Use a positive even budget and a minimum-use and cost in [0, 1].")
    if len(set(config.workers)) != len(config.workers):
        parser.error("Choose distinct conditional worker counts.")
    if config.blll_proposals < 0 or not 0 <= config.blll_beta < float("inf"):
        parser.error("BLLL proposals and inverse temperature must be finite and nonnegative.")
    return config


if __name__ == "__main__":
    run(arguments())
