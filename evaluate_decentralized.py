"""Replay matched EGVA queries and benchmark peer coordination on frozen forecasts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

from adaptive_parallel import speculative_trial
from allocation import Box, Observation, make_grid
from decentralized_reservations import CENTRALIZED, DECENTRALIZED, PrefixGame, coordinate
from multi_agent import POLICIES, accepted_evidence
from single_agent import ROOT, score_budgets
from vision import atomic_json

ARMS = (
    ("greedy", "conditional_batch", "dependency"),
    ("individual", CENTRALIZED[0], "dependency"),
    ("exhaustive", CENTRALIZED[1], "dependency"),
    ("blll", CENTRALIZED[2], "dependency"),
    ("peer_br", DECENTRALIZED[0], "dependency"),
    ("peer_blll", DECENTRALIZED[1], "dependency"),
    ("broadcast_br", DECENTRALIZED[0], "broadcast"),
    ("broadcast_blll", DECENTRALIZED[1], "broadcast"),
)
STRESS = {
    "unilateral_replacement": ({("B",): .40, ("C",): .32, ("D", "C", "E", "F"): .28}, {"F"}),
    "pair_complementarity": ({("B", "C", "F"): .20, (): .80}, {"F"}),
    "three_way_complementarity": ({("B", "C", "D", "F"): .20, (): .80}, {"F"}),
}
RESPONSE = {"wall_s": 0, "cold_load_s": 0, "input_tokens": 0, "output_tokens": 0}


class ReplayModel:
    def __init__(self, data):
        self.observations = {tile: tuple(Observation(**record) for record in rows)
                             for tile, rows in data.items()}

    def inspect(self, image, question, crop, *, image_edge):
        try:
            return self.observations[crop.id], RESPONSE, True
        except KeyError as error:
            raise RuntimeError(f"No saved reply for question {question['id']}, crop {crop.id}") from error


def order_support(history, size):
    support = {}
    for crop, observations in history:
        points = Counter(tuple(obs.point) for obs in observations if obs.status == "present" and obs.point is not None)
        for index, obs in enumerate(observations):
            if obs.status == "present" and obs.point is not None and points[tuple(obs.point)] == 1:
                support.setdefault(index, (crop, obs.point))
    return support, [i for i in range(size) if i not in support]


def run_case(pool, case, method, communication, settings):
    q = case["question"]
    priors = case["priors"]
    crops = make_grid(*case["size"], 6, .25)
    model = ReplayModel(case["observations"])
    config = SimpleNamespace(cost=.015, budget=6, prefix_planning=True, minimum_use=.25, image_edge=640,
                             peer_communication=communication, blll_proposals=settings.proposals,
                             blll_beta=settings.beta, coordination_seed=settings.seed, coordination_audit=True)
    custom = q["kind"] == "order"

    def read_order_state(history):
        support, missing = order_support(history, len(q["evidence"]))
        answer = None
        if not missing:
            order = sorted(support, key=lambda index: support[index][1][0])
            answer = [q["evidence"][index] for index in order]
        return [], answer, missing

    history, calls, batches, answer, decisions = speculative_trial(
        model, pool, None, q, crops, priors, method, config, 5,
        read_state=read_order_state if custom else None,
    )
    correct = answer == case["expected"]
    grounded = None
    grounding_proxy = None
    if custom:
        support, missing = order_support(history, len(q["evidence"]))
        width, height = case["size"]
        localized = []
        for index, (crop, (x, y)) in support.items():
            tx, ty = case["centers"][index]
            box = crop.box
            localized.append(box.left <= tx <= box.right and box.top <= ty <= box.bottom
                             and abs(x - tx) <= .05 * width and abs(y - ty) <= .05 * height)
        grounding_proxy = correct and not missing and all(localized)
    else:
        accepted = accepted_evidence(history, q, priors, POLICIES["egva_shared"])
        boxes = [Box(*bounds) for bounds in case["boxes"]]
        scored = score_budgets(q, accepted, calls, answer, case["expected"], boxes, 0, config.budget)[str(config.budget)]
        grounded = scored["grounded_correct"]
        assert scored["answer"] == answer and scored["correct"] == correct
    rounds = [decision["coordination"] for decision in decisions if "coordination" in decision]
    return {
        "answer": answer, "correct": correct, "grounded": grounded, "custom_grounding_proxy": grounding_proxy,
        "crop_calls": len(calls), "dispatches": len(batches), "accepted": [crop.id for crop, _ in history],
        "batches": [entry["reservations"] for entry in batches], "coordination_rounds": rounds,
    }


def summarize_trials(trials):
    rounds = [entry for trial in trials for entry in trial["coordination_rounds"]]
    message_kinds = Counter()
    for row in rounds:
        message_kinds.update(row["messages"])
    return {
        "questions": len(trials), "correct": sum(row["correct"] for row in trials),
        "grounded": sum(row["grounded"] is True for row in trials),
        "grounding_questions": sum(row["grounded"] is not None for row in trials),
        "custom_grounded_proxy": sum(row["custom_grounding_proxy"] is True for row in trials),
        "crop_calls": sum(row["crop_calls"] for row in trials), "dispatches": sum(row["dispatches"] for row in trials),
        "coordination_rounds": len(rounds), "mean_final_potential": mean(row["potential"] for row in rounds),
        "mean_optimality_gap": mean(row["optimality_gap"] for row in rounds),
        "max_optimality_gap": max(row["optimality_gap"] for row in rounds),
        "peer_messages": sum(message_kinds.values()), "message_types": dict(message_kinds),
        "revisions": sum(row["revisions"] for row in rounds),
        "remote_reservation_entries": sum(row["remote_reservation_entries"] for row in rounds),
        "occupancy_entries": sum(row["occupancy_entries"] for row in rounds),
        "planning_s": sum(row["planning_s"] for row in rounds),
        "coordination_s": sum(row["coordination_s"] for row in rounds),
        "median_coordination_s": median(row["coordination_s"] for row in rounds),
    }


def benchmark_game(paths, buffered, backup_slots, cutoff, settings, seeds):
    optimum = PrefixGame(paths, buffered, backup_slots, cutoff).optimum(())[1]
    summary = {}
    for label, method, communication in ARMS:
        rows = []
        for seed in seeds:
            reservations, stats = coordinate(paths, buffered, backup_slots, cutoff, method,
                                             communication=communication, proposals=settings.proposals,
                                             beta=settings.beta, seed=seed)
            active = [crop for crop in reservations if crop is not None]
            assert len(active) <= backup_slots and not set(active).intersection(buffered)
            assert len(set(active)) == len(active)
            rows.append(stats)
        summary[label] = {
            "runs": len(rows), "mean_final_potential": mean(row["potential"] for row in rows),
            "mean_optimality_gap": mean(max(0, optimum - row["potential"]) for row in rows),
            "optimal_runs": sum(abs(optimum - row["potential"]) < 1e-10 for row in rows),
            **{f"mean_{key}": mean(row[key] for row in rows) for key in (
                "peer_messages", "revisions", "occupancy_entries", "remote_reservation_entries", "coordination_s")},
        }
    return {"optimal_potential": optimum, "methods": summary}


def run_scalability(settings):
    tiles = tuple(f"r{i:02}" for i in range(12))
    results = []
    for total_workers in (2, 4, 8, 16, 32):
        for path_length in (1, 3, 6):
            paths = {tuple(tiles[(index + step) % len(tiles)] for step in range(path_length)): 1 / len(tiles)
                     for index in range(len(tiles))}
            results.append({"workers": total_workers, "path_length": path_length, "candidate_tiles": len(tiles),
                            **benchmark_game(paths, set(), total_workers - 1, .05, settings,
                                             range(settings.seed, settings.seed + 3))})
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "results/decentralized_replay_inputs.json.gz")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proposals", type=int, default=256)
    parser.add_argument("--beta", type=float, default=12)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.proposals < 0 or not 0 <= args.beta < float("inf"):
        parser.error("Proposals and inverse temperature must be finite and nonnegative.")
    with gzip.open(args.inputs, "rt") as source:
        inputs = json.load(source)
    cases = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        for item in inputs["cases"]:
            methods = {label: run_case(pool, item, method, communication, args)
                       for label, method, communication in ARMS}
            cases.append({"cohort": item["cohort"], "id": item["question"]["id"], "methods": methods})
    summary = {label: summarize_trials([case["methods"][label] for case in cases]) for label, _, _ in ARMS}
    print("Matched replay:", {label: (data["correct"], data["crop_calls"], data["dispatches"], data["peer_messages"])
                             for label, data in summary.items()}, flush=True)
    stress = {name: benchmark_game(paths, buffered, 3, .25, args, range(args.seed, args.seed + 100))
              for name, (paths, buffered) in STRESS.items()}
    print("Controlled forecasts complete.", flush=True)
    scaling = run_scalability(args)
    atomic_json(args.output, {
        "config": {"model_digest": inputs["model_digest"], "proposals": args.proposals, "beta": args.beta,
                   "seed": args.seed, "replay_workers": 5, "crop_budget": 6, "replay_cutoff": .25,
                   "scale_cutoff": .05, "timing": "In-process CPU planning, excludes dispatch and network latency",
                   "messages": "Point-to-point token, lease, occupancy query, announcement, and checkpoint traffic",
                   "revisions": "Accepted action changes including initial reservations"},
        "replay": summary, "cases": cases, "controlled": stress, "scalability": scaling,
    })


if __name__ == "__main__":
    main()
