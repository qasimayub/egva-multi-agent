"""Compare batched EGVA, centralized greedy, and private routing on V*Bench."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from time import perf_counter
from urllib.request import Request, urlopen

from allocation import (
    corroborate_locations, crop_evidence_scores, distinct_sightings, evidence_answer,
    make_grid, unresolved_evidence,
)
from single_agent import ROOT, audit_inspections, ground_truth, images_and_questions, route_crops, score_budgets
from team_allocation import TOLERANCE, allocate, shared_optimum
from vision import CLIP_REVISION, ClipRouter, Qwen, atomic_json


@dataclass(frozen=True)
class Policy:
    feedback: str = "fixed"
    sweeps: bool = False
    private_view: bool = False
    static: bool = False
    corroborate: bool = False


POLICIES = {
    "static_clip": Policy(static=True),
    "central_greedy": Policy(),
    "egva_shared": Policy(sweeps=True),
    "central_greedy_bounded": Policy(feedback="shared"),
    "egva_shared_bounded": Policy(feedback="shared", sweeps=True),
    "private_reservations": Policy(feedback="private", private_view=True),
    "egva_private_common": Policy(feedback="private", sweeps=True),
    "central_greedy_corroborated": Policy(corroborate=True),
    "egva_shared_corroborated": Policy(sweeps=True, corroborate=True),
}
DEFAULT_POLICIES = [name for name, policy in POLICIES.items() if not policy.corroborate]


def inspect_reservations(pool, model, image, question, reservations, image_edge, *, parallel=True):
    def inspect(reservation):
        agent, crop = reservation
        start = perf_counter()
        observations, response, cached = model.inspect(image, question, crop, image_edge=image_edge)
        return agent, crop, observations, response, cached, perf_counter() - start

    start = perf_counter()
    results = list(pool.map(inspect, reservations)) if parallel else list(map(inspect, reservations))
    return results, perf_counter() - start


def score_divergence(matrices):
    return max(
        (abs(a - b) for left, right in combinations(matrices, 2)
         for crop in left for a, b in zip(left[crop], right[crop], strict=True)),
        default=0.0,
    )


def accepted_evidence(history, question, priors, policy):
    if question["kind"] != "horizontal":
        return history
    accepted = distinct_sightings(history, priors)
    return corroborate_locations(accepted) if policy.corroborate else accepted


def team_trial(model, pool, image, question, crops, priors, policy, agents, round_limit, config):
    cost = config.cost * 16 / len(crops)
    available = list(crops)
    per_agent = [[] for _ in range(agents)]
    history = []
    calls = []
    rounds = []
    answer = None
    use_coordinates = question["kind"] == "horizontal"
    stop = "round_limit"
    for step in range(round_limit):
        if not available:
            stop = "no_crops"
            break
        accepted = accepted_evidence(history, question, priors, policy)
        unresolved = unresolved_evidence(question["kind"], accepted, question["choices"])
        allocation_start = perf_counter()
        order = [(question["id"] + step + offset) % agents for offset in range(agents)]
        slots = min(len(available), agents)
        order = order[:slots]
        round_scores = [crop_evidence_scores(priors, available, accepted, unresolved)]
        if policy.feedback == "shared":
            round_scores = [
                crop_evidence_scores(priors, available, accepted, unresolved, bonus=config.bonus)
            ]
        if policy.feedback == "private":
            round_scores = [
                crop_evidence_scores(priors, available, own, unresolved, bonus=config.bonus)
                for own in per_agent
            ]
        else:
            round_scores *= agents

        if policy.static:
            sorted_crops = sorted(available, key=lambda tile: (-sum(priors[tile.id]), tile.id))
            picks = [None] * agents
            for agent, crop in zip(order, sorted_crops[:slots], strict=True):
                picks[agent] = crop.id
            decisions = {"first_pass": picks, "sweeps": 0, "revisions": 0}
        else:
            picks, decisions = allocate(round_scores, order, cost, sweeps=policy.sweeps,
                                        private_view=policy.private_view)
        allocation_seconds = perf_counter() - allocation_start
        if policy.sweeps and decisions["max_unilateral_improvement"] > TOLERANCE:
            raise RuntimeError("A committed potential-game round has a profitable feasible deviation.")
        if not policy.static and policy.feedback != "private":
            optimum = shared_optimum(round_scores[0], slots, cost)
            decisions["shared_optimality_gap"] = max(0, optimum - decisions["potential_after"])
        divergence = score_divergence(round_scores) if policy.feedback == "private" else 0.0
        by_id = {crop.id: crop for crop in available}
        reservations = [(agent, by_id[picks[agent]]) for agent in order if picks[agent] is not None]
        if not reservations:
            stop = "idle"
            break

        output, inspection_seconds = inspect_reservations(pool, model, image, question, reservations,
                                                          config.image_edge)
        new_claims = [(crop, observations) for _, crop, observations, _, _, _ in output]
        for agent, crop, observations, response, cached, seconds in output:
            history.append((crop, observations))
            calls.append({"kind": "inspect", "agent": agent, "round": step + 1, "crop": crop.id,
                          "box": crop.box.xyxy, "observations": [asdict(item) for item in observations],
                          "response": response, "cache_hit": cached, "request_wall_s": seconds,
                          "before_inspection": len(history)})
            available.remove(crop)
        local_claims = distinct_sightings(new_claims, priors) if use_coordinates else new_claims
        for (agent, *_), claim in zip(output, local_claims, strict=True):
            per_agent[agent].append(claim)

        accepted = accepted_evidence(history, question, priors, policy)
        answer, support = evidence_answer(question["kind"], accepted, question["choices"])
        rounds.append({
            "round": step + 1, "agent_order": order, "unresolved_at_start": unresolved,
            "reservations": picks, "allocation_s": allocation_seconds, "dispatch_wall_s": inspection_seconds,
            "private_score_divergence": divergence, "fresh_requests": sum(not entry[4] for entry in output),
            "answer_after_batch": answer, "support_after_batch": support, **decisions,
        })
        if answer is not None:
            stop = "answered"
            break
    return history, calls, rounds, answer, stop


def benchmark(model, pool, examples, routes, repeats, image_edge):
    """Compare scheduling with a fresh server context and a warm model in each arm."""
    rows = []
    for trial, (question, image) in enumerate(examples[:repeats]):
        crops, routed = routes[question["id"]]
        chosen = sorted(crops, key=lambda crop: (-sum(routed["priors"][crop.id]), crop.id))[:3]
        reservations = list(enumerate(chosen))
        modes = (False, True) if trial % 2 == 0 else (True, False)
        record = {"id": question["id"], "crops": [tile.id for tile in chosen],
                  "order": ["parallel" if mode else "serial" for mode in modes]}
        for parallel in modes:
            request = Request(
                model.host + "/api/generate",
                json.dumps({"model": model.model, "keep_alive": 0}).encode(),
                {"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=60) as response:
                response.read()
            warm = next(crop for crop in crops if crop not in chosen)
            model.inspect(image, question, warm, image_edge=image_edge)
            output, seconds = inspect_reservations(pool, model, image, question, reservations,
                                                   image_edge, parallel=parallel)
            record["parallel" if parallel else "serial"] = {
                "wall_s": seconds, "calls": len(output),
                "request_wall_s": [item[5] for item in output],
                "input_tokens": [item[3]["input_tokens"] for item in output],
                "cached_calls": sum(item[4] for item in output),
            }
        rows.append(record)
        print(f"Fresh requests #{question['id']}: serial {record['serial']['wall_s']:.2f}s, "
              f"parallel {record['parallel']['wall_s']:.2f}s", flush=True)
    return rows


def run(config):
    examples = list(images_and_questions("pilot", config.ids, config.fetch))
    if not examples:
        raise ValueError("No pilot images match the requested IDs.")
    router = ClipRouter(config.clip_dir, config.clip_device)
    routes = {}
    for question, image in examples:
        crops = make_grid(*image.size, 6, 0.25)
        routed = route_crops(router, question, image, crops, 6, 0.25, 0.05, config.clip_device)
        routes[question["id"]] = crops, routed
    del router
    model = Qwen(config.host, None if config.benchmark else ROOT / ".cache/observations")
    settings = {
        "layouts": [list(layout) for layout in config.layouts],
        "clip_revision": CLIP_REVISION, "qwen": model.model, "qwen_digest": model.digest,
        "grid": 6, "overlap": 0.25, "image_edge": config.image_edge,
        "bonus": config.bonus, "cost_at_4x4": config.cost,
        "policies": config.policies,
    }
    with ThreadPoolExecutor(max_workers=max(3, *(agents for agents, _ in config.layouts))) as pool:
        if config.benchmark:
            timings = benchmark(model, pool, examples, routes, config.benchmark, config.image_edge)
            atomic_json(config.output, {"config": settings, "paired_batches": timings})
            return
        gold = json.loads((ROOT / "data/oracle.json").read_text())
        report = {"config": settings, "results": []}
        for agents, round_limit in config.layouts:
            budget = agents * round_limit
            names = config.policies if agents > 1 else ["egva_shared"]
            for question, image in examples:
                qid = question["id"]
                crops, routed = routes[qid]
                expected, boxes = ground_truth(question, gold)
                for name in names:
                    history, calls, rounds, answer, stop = team_trial(
                        model, pool, image, question, crops, routed["priors"],
                        POLICIES[name], agents, round_limit, config,
                    )
                    accepted = accepted_evidence(history, question, routed["priors"], POLICIES[name])
                    metrics = score_budgets(
                        question, accepted, calls, answer, expected, boxes, routed["seconds"], budget,
                    )[str(budget)]
                    # Times reconstructed from individual cached calls cannot measure parallel latency.
                    metrics.pop("estimated_warm_seconds")
                    audit_inspections(history, calls, boxes)
                    report["results"].append({
                        "id": qid, "policy": name if agents > 1 else "sequential",
                        "agents": agents, "round_limit": round_limit, "budget": budget,
                        "expected": expected, "outcome": metrics, "stop": stop,
                        "rounds": rounds, "trace": calls, "clip_s": routed["seconds"],
                    })
                    revisions = sum(batch["revisions"] for batch in rounds)
                    print(f"{agents}x{round_limit} #{qid} {name:24} "
                          f"grounded={metrics['grounded_correct']} calls={len(calls)} "
                          f"rounds={len(rounds)} revisions={revisions}", flush=True)
                    atomic_json(config.output, report)


def layout(value):
    try:
        agents, rounds = map(int, value.lower().split("x"))
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use agents x rounds, for example 3x4.") from error
    if not 1 <= agents <= 3 or rounds < 1:
        raise argparse.ArgumentTypeError("Use one to three agents and at least one round.")
    return agents, rounds


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layouts", type=layout, nargs="+", default=[(1, 6), (3, 2), (2, 3), (3, 4), (1, 12)])
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=DEFAULT_POLICIES)
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--host", default="http://127.0.0.1:11446")
    parser.add_argument("--clip-dir", type=Path)
    parser.add_argument("--clip-device", default="cpu")
    parser.add_argument("--image-edge", type=int, default=640)
    parser.add_argument("--bonus", type=float, default=0.10)
    parser.add_argument("--cost", type=float, default=0.015)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--benchmark", type=int, default=0, help="Run this many paired fresh three-crop batches.")
    parser.add_argument("--output", type=Path, required=True)
    config = parser.parse_args()
    if not 0 <= config.bonus <= 1 or not 0 <= config.cost <= 1 or config.benchmark < 0:
        parser.error("Use a bonus and cost in [0, 1] and a nonnegative benchmark count.")
    return config


if __name__ == "__main__":
    run(arguments())
