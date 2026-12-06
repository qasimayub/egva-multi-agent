"""Run or audit the real-image single-agent EGVA pilot."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen

from allocation import (
    Box, center_order, crop_utilities, distinct_sightings, evidence_answer, make_grid,
    miss_multiplier, observation_matches, oracle_crops, unresolved_evidence, verify_sightings,
    unverified_support, zoom_sightings,
)
from vision import CLIP_REVISION, ClipRouter, Qwen, atomic_json

ROOT = Path(__file__).resolve().parent
DATASET = "https://huggingface.co/datasets/craigwu/vstar_bench/resolve/d9ae62c903da0c98336e85c5ee89cd863b04b4da/"
POLICIES = ("full_frame", "center", "clip_static", "checklist", "egva", "egva_distinct",
            "egva_disambiguate", "bounded", "bounded_soft", "bounded_point", "bounded_verified",
            "bounded_zoom", "oracle")
CLIP_POLICIES = {"clip_static", "egva", "egva_distinct", "egva_disambiguate", "bounded", "bounded_soft",
                 "bounded_point", "bounded_verified", "bounded_zoom"}
BUDGETS = (1, 3, 6)
FULL_FRAME = "full_frame"


def images_and_questions(split, selected, fetch):
    from PIL import Image, ImageOps

    manifest = json.loads((ROOT / "data/questions.json").read_text())
    for question in manifest:
        if question["split"] != split or selected and question["id"] not in selected:
            continue
        path = ROOT / "data/images" / question["image_file"]
        if not path.exists() and fetch:
            with urlopen(DATASET + question["source_path"], timeout=90) as response:
                data = response.read()
            if sha256(data).hexdigest() != question["sha256"]:
                raise ValueError(f"Dataset checksum mismatch for {question['id']}.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Run with --fetch to retrieve the pinned image.")
        if sha256(path.read_bytes()).hexdigest() != question["sha256"]:
            raise ValueError(f"Image file changed for {question['id']}.")
        with Image.open(path) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
        yield question, image


def ground_truth(question, labels):
    gold = labels[str(question["id"])]
    boxes = [Box(x, y, x + width, y + height) for x, y, width, height in gold["boxes_xywh"]]
    return gold["answer"], boxes


def route_crops(router, question, image, crops, grid, overlap, temperature, device):
    signature = ("pad224-v1", CLIP_REVISION, question["sha256"], question["evidence"],
                 grid, overlap, temperature, device)
    key = sha256(json.dumps(signature).encode()).hexdigest()
    path = ROOT / ".cache/routes" / f"{key}.json"
    if path.exists():
        return json.loads(path.read_text())
    priors, cosine, seconds = router.route(image, crops, question["evidence"], temperature)
    result = {"priors": priors, "cosines": dict(zip(priors, cosine)), "seconds": seconds}
    atomic_json(path, result)
    return result


def geometry_summary(crops, boxes, priors):
    coverage = [[crop.id for crop in crops if crop.box.covers(box)] for box in boxes]
    best_ranks = []
    for index, containing in enumerate(coverage):
        ranking = sorted(crops, key=lambda crop: (-priors[crop.id][index], crop.id))
        best_ranks.append(next((rank for rank, crop in enumerate(ranking, 1) if crop.id in containing), None))
    oracle = oracle_crops(crops, boxes)
    neighbor_distance = None
    if len(boxes) == 2 and all(coverage):
        found = [[crop for crop in crops if crop.id in ids] for ids in coverage]
        neighbor_distance = min(abs(a.row - b.row) + abs(a.col - b.col) for a in found[0] for b in found[1])
    return {
        "tile_size_first_px": [crops[0].box.width, crops[0].box.height],
        "containing_crops": coverage,
        "first_evidence_rank": best_ranks,
        "oracle_crop_ids": [crop.id for crop in oracle],
        "min_grid_distance": neighbor_distance,
    }


def run_policy(question, image, crops, routed, vlm, policy, config, oracle=None):
    if policy == FULL_FRAME:
        answer, record, cached = vlm.full_frame(image, question)
        return [], [{"kind": FULL_FRAME, "response": record, "cache_hit": cached}], answer, []

    priors = routed["priors"]
    centers = center_order(crops, *image.size)
    static = sorted(crops, key=lambda crop: (-sum(priors[crop.id]), crop.id))
    sequence = {"center": centers, "clip_static": static, "oracle": oracle}.get(policy)
    available = crops.copy()
    history = []
    calls = []
    answer, support = None, []
    effective = history
    verify = policy == "bounded_verified" and question["kind"] == "horizontal"
    zoom = policy == "bounded_zoom" and question["kind"] == "horizontal"
    distinct = policy in {"egva_distinct", "egva_disambiguate"} and question["kind"] == "horizontal"
    collision_priors = priors if policy == "egva_disambiguate" else None
    verdicts = {}
    spent = 0
    while spent < config.max_budget:
        if zoom and answer:
            pending = unverified_support(support, verdicts)
            if not pending:
                break
            crop_id, index = min(pending, key=lambda item: priors[item[0]][item[1]])
            observation = next(items[index] for tile, items in history if tile.id == crop_id)
            target = question["verification"][index]
            confirmed, box, record, cached = vlm.verify_zoom(image, observation.point, target)
            verdicts[crop_id, index] = confirmed
            spent += 1
            calls.append({"kind": "verify_zoom", "crop": crop_id, "evidence_index": index,
                          "box": box, "point": observation.point, "confirmed": confirmed,
                          "response": record, "cache_hit": cached, "before_inspection": spent})
            effective = zoom_sightings(history, verdicts)
            answer, support = evidence_answer(question["kind"], effective, question["choices"])
            continue
        if not available or (answer and policy != "oracle"):
            break
        if sequence is not None:
            if len(history) >= len(sequence):
                break
            crop = sequence[len(history)]
            decision = None
        elif policy == "checklist":
            pick, record, cached = vlm.select(image, question, available, history)
            calls.append({"kind": "checklist", "response": record, "cache_hit": cached,
                          "before_inspection": spent + 1})
            if pick is None:
                break
            crop = next(candidate for candidate in available if candidate.id == pick)
            decision = None
        else:
            unresolved = unresolved_evidence(question["kind"], effective, question["choices"])
            bonus = config.bonus if policy.startswith("bounded") else 0
            miss_strength = config.miss_strength if policy == "bounded_soft" else 0
            frame_size = image.size if policy == "bounded_point" else None
            if frame_size:
                bonus *= 16 / len(crops)
            start = perf_counter()
            scores = crop_utilities(priors, available, effective, unresolved, bonus, miss_strength, frame_size)
            if not scores:
                break
            crop = min(available, key=lambda candidate: (-scores[candidate.id], candidate.id))
            cost = config.cost * 16 / len(crops)
            if scores[crop.id] <= cost:
                break
            decision = {"unresolved": unresolved, "net_utility": scores[crop.id] - cost,
                        "scores": scores, "bonus": bonus, "miss_strength": miss_strength,
                        "spatial_rule": "point_distance" if frame_size else "grid_neighbors",
                        "seconds": perf_counter() - start}
        observations, record, cached = vlm.inspect(image, question, crop, image_edge=config.image_edge)
        history.append((crop, observations))
        available.remove(crop)
        spent += 1
        if verify:
            effective = verify_sightings(history, priors)
        if zoom:
            effective = zoom_sightings(history, verdicts)
        if distinct:
            effective = distinct_sightings(history, collision_priors)
        belief = {}
        if decision is not None:
            strength = decision["miss_strength"]
            belief = {
                "clip_prior": priors[crop.id],
                "retained_relevance": [
                    prior * miss_multiplier(crop, index, history, strength)
                    for index, prior in enumerate(priors[crop.id])
                ],
                "eligible_for_reinspection": False,
            }
        calls.append({"kind": "inspect", "crop": crop.id, "box": crop.box.xyxy,
                      "observations": [asdict(item) for item in observations],
                      "decision": decision, "belief": belief, "response": record, "cache_hit": cached,
                      "before_inspection": spent})
        if verify or distinct:
            calls[-1]["accepted_statuses"] = {
                visited.id: [obs.status for obs in accepted] for visited, accepted in effective
            }
        answer, support = evidence_answer(question["kind"], effective, question["choices"])
    if zoom and unverified_support(support, verdicts):
        answer, support = None, []
    return history, calls, answer, support


def score_budgets(question, history, calls, full_answer, oracle_answer, boxes, route_seconds, max_budget,
                  verification_priors=None, zoom=False, distinct=False, collision_priors=None):
    scores = {}
    for budget in sorted({n for n in BUDGETS if n <= max_budget} | {max_budget}):
        included = [call for call in calls if call.get("before_inspection", 0) <= budget]
        prefix = history[:sum(call["kind"] == "inspect" for call in included)]
        verdicts = {
            (call["crop"], call["evidence_index"]): call["confirmed"]
            for call in included if call["kind"] == "verify_zoom"
        }
        if included and included[0]["kind"] == FULL_FRAME:
            answer, support, grounded = full_answer, [], None
        else:
            accepted = verify_sightings(prefix, verification_priors) if verification_priors else prefix
            if zoom:
                accepted = zoom_sightings(accepted, verdicts)
            if distinct:
                accepted = distinct_sightings(accepted, collision_priors)
            answer, support = evidence_answer(question["kind"], accepted, question["choices"])
            if zoom and unverified_support(support, verdicts):
                answer, support = None, []
            evidence_supported = [
                any(
                    crop.id == support[index] and observation_matches(crop, observations[index], box)
                    for crop, observations in accepted
                )
                for index, box in enumerate(boxes)
            ] if len(support) == len(boxes) else []
            grounded = bool(evidence_supported) and all(evidence_supported)
        visible = [
            any(crop.box.covers(box) for crop, _ in prefix)
            for box in boxes
        ]
        valid = [
            any(observation_matches(crop, observations[index], box) for crop, observations in prefix)
            for index, box in enumerate(boxes)
        ]
        seconds = sum(max(0, call["response"]["wall_s"] - call["response"]["cold_load_s"]) for call in included)
        seconds += sum(call["decision"]["seconds"] for call in included if call.get("decision"))
        scores[str(budget)] = {
            "answer": answer, "correct": answer == oracle_answer, "grounded": grounded,
            "grounded_correct": None if grounded is None else grounded and answer == oracle_answer,
            "support": support, "box_coverage": visible, "localized_evidence": valid,
            "crop_calls": sum(call["kind"] in {"inspect", "verify_zoom"} for call in included),
            "model_calls": len(included),
            "estimated_warm_seconds": seconds + route_seconds,
            "input_tokens": sum(call["response"]["input_tokens"] or 0 for call in included),
            "output_tokens": sum(call["response"]["output_tokens"] or 0 for call in included),
        }
    return scores


def audit_inspections(history, calls, boxes):
    inspections = [call for call in calls if call["kind"] == "inspect"]
    for call, (crop, observations) in zip(inspections, history, strict=True):
        call["evaluation"] = [
            {"target_fully_in_crop": crop.box.covers(box),
             "correctly_localized": observation_matches(crop, observation, box)}
            for observation, box in zip(observations, boxes, strict=True)
        ]


def run(config):
    examples = list(images_and_questions(config.split, config.ids, config.fetch))
    if not examples:
        raise ValueError("No examples match the split and selected IDs.")
    gold = json.loads((ROOT / "data/oracle.json").read_text())
    router = ClipRouter(config.clip_dir, config.clip_device)
    model = None
    if config.stage != "geometry":
        model = Qwen(config.host, ROOT / ".cache/observations")
    all_rows = []
    settings = {
        "stage": config.stage, "split": config.split, "grids": config.grids, "overlap": config.overlap,
        "image_edge": config.image_edge, "max_budget": config.max_budget, "bonus": config.bonus,
        "miss_strength": config.miss_strength, "cost_at_4x4": config.cost,
        "clip_temperature": config.temperature, "clip_revision": CLIP_REVISION,
        "qwen": {"id": model.model, "digest": model.digest} if model else None,
    }
    report = {"config": settings, "geometry": [], "results": all_rows}
    for size in config.grids:
        for question, image in examples:
            oracle_answer, boxes = ground_truth(question, gold)
            crops = make_grid(*image.size, size, config.overlap)
            routed = route_crops(router, question, image, crops, size, config.overlap,
                                 config.temperature, config.clip_device)
            geometry = geometry_summary(crops, boxes, routed["priors"])
            row = {"id": question["id"], "grid": size, "image_size": image.size,
                   "expected": oracle_answer, "target_boxes": [box.xyxy for box in boxes],
                   "clip_seconds": routed["seconds"], **geometry}
            report["geometry"].append(row)
            print(f"{size}x{size} #{row['id']} oracle={row['oracle_crop_ids']} "
                  f"CLIP first hits={row['first_evidence_rank']} ({routed['seconds']:.2f}s)", flush=True)
            if config.stage == "geometry":
                atomic_json(config.output, report)
                continue

            policies = {"smoke": ("oracle", FULL_FRAME)}.get(config.stage, config.policies)
            for policy in policies:
                oracle = oracle_crops(crops, boxes) if policy == "oracle" else None
                used_clip = policy in CLIP_POLICIES
                history, calls, answer, _ = run_policy(question, image, crops, routed, model, policy, config, oracle)
                metrics = score_budgets(question, history, calls, answer, oracle_answer, boxes,
                                        routed["seconds"] if used_clip else 0, config.max_budget,
                                        verification_priors=routed["priors"] if policy == "bounded_verified"
                                        and question["kind"] == "horizontal" else None,
                                        zoom=policy == "bounded_zoom" and question["kind"] == "horizontal",
                                        distinct=policy in {"egva_distinct", "egva_disambiguate"}
                                        and question["kind"] == "horizontal",
                                        collision_priors=routed["priors"] if policy == "egva_disambiguate" else None)
                audit_inspections(history, calls, boxes)
                all_rows.append({"id": question["id"], "grid": size, "policy": policy,
                                 "expected": oracle_answer, "metrics": metrics, "trace": calls})
                print(f"  {policy:13} {'/'.join(crop.id for crop, _ in history) or '-':35} "
                      f"{str(answer):8} expected {oracle_answer}", flush=True)
                atomic_json(config.output, report)
    return report


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("geometry", "smoke", "run"), default="run")
    parser.add_argument("--split", choices=("dev", "pilot"), default="pilot")
    parser.add_argument("--ids", type=int, nargs="+")
    parser.add_argument("--grids", type=int, nargs="+", default=[6])
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument("--max-budget", type=int, default=6)
    parser.add_argument("--image-edge", type=int, default=640)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--bonus", type=float, default=0.10)
    parser.add_argument("--miss-strength", type=float, default=0.5)
    parser.add_argument("--cost", type=float, default=0.015)
    parser.add_argument("--clip-dir", type=Path)
    parser.add_argument("--clip-device", default="cpu")
    parser.add_argument("--host", default="http://127.0.0.1:11445")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    config = parser.parse_args(argv)
    if config.max_budget < 1 or config.image_edge < 32 or config.temperature <= 0:
        parser.error("Budget and temperature must be positive and image edge must be at least 32.")
    if not 0 <= config.bonus <= 1 or not 0 <= config.miss_strength <= 1 or not 0 <= config.cost <= 1:
        parser.error("Bonus, miss strength and cost must be within [0, 1].")
    return config


if __name__ == "__main__":
    run(arguments())
