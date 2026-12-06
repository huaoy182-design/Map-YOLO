"""Replay the frozen Map-YOLO protocols and export journal supplement evidence."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import re
import sys
import zipfile
from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict, replace
from decimal import Decimal
from math import ceil, isclose, prod
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile, TemporaryDirectory


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
FINAL = ROOT / "runs/route_b/final"
REVISION = ROOT / "runs/route_b/revision"
STAGE4 = ROOT / "runs/stage4"
OFFICIAL_GT = ROOT / "runs/stage3/data/visdrone/official_val.json"
TESTDEV_GT = ROOT / "data/visdrone/official_test_dev.json"
STRONG_WEIGHTS = Path("runs/route_b/baselines/T0_1280/weights/last.pt")
FULL_1280 = "B2_T0_1280@1280"
ROUTE7 = "RB7_p3_cluster_pack672_SniperNWD"
ROUTE8 = "RB8_p3_cluster_pack960_SniperNWD"
BUDGETS = (0, 1, 2, 4, 6, 8)
STAGES = ("e1_k_budget", "e2_dota_stratified", "e3_resource_audit", "e4_failure_cases", "e5_robustness")
METHOD_LABELS = ("Full-640", "Full-1280", "RB8 (640 px, K=4)", "RB8 (640 px, K=8)", "Full SAHI-640 / NMS")
PIXEL_RATIO = ("Mean per-image nominal source-window area / native frame area; overlapping windows "
               "count once per pass. Whole-frame 1280 input counts as one frame, and ordinary "
               "whole-frame 512/640 inputs count as zero. Network padding and resampling are excluded.")
STAGE_GROUPS = {
    "decode_ms": ("decode_ms",),
    "scout_cg_ms": ("baseline_preprocess_ms", "baseline_forward_ms", "baseline_nms_remap_ms",
                    "scout_preprocess_ms", "scout_forward_ms", "scout_nms_remap_ms"),
    "p3_selector_ms": ("scout_p3_extract_ms", "scout_p3_heatmap_ms", "reliable_boxes_ms",
                       "prior_ms", "select_ms"),
    "packing_sniper_cg_ms": ("pack_ms", "sniper_preprocess_ms", "sniper_forward_ms", "sniper_nms_remap_ms"),
    "unpack_fusion_ms": ("unpack_ms", "fusion_ms"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_file(path, write):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=OUT, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            write(stream)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Wrote {path}", flush=True)


def write_json(stem, value):
    write_file(OUT / f"{stem}.json", lambda stream: json.dump(value, stream, indent=2, allow_nan=False))


def write_csv(stem, rows):
    def emit(stream):
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)

    write_file(OUT / f"{stem}.csv", emit)


def publish(stem, rows, **metadata):
    write_json(stem, dict(metadata=metadata, rows=rows))
    write_csv(stem, rows)


def forward_cost(pipeline, calls):
    from stage4_common import gflops

    total = 0.0
    for _, model, size, shape in calls:
        key = model, tuple(shape)
        if key not in pipeline.flops:
            pipeline.flops[key] = gflops(pipeline.detector(model, size), shape)
        total += pipeline.flops[key]
    return total


def run_dota(args):
    import numpy as np
    import benchmark_dota_cross_dataset as dota
    from run_route_b_final_benchmark import ROUTES, _check_freeze_unchanged, _environment, _validate_freeze

    lock, digest, frozen, _ = _validate_freeze()
    settings = dict(lock["settings"], half=False)
    if args.device:
        settings["device"] = args.device
    path = ROOT / settings["weights"]["SniperNWD"]
    training = read_json(path.parents[1] / "training_manifest.json")
    weights = settings["weights_sha256"]
    if (training["ultralytics_args"]["seed"], training["checkpoint_sha256"], training["init_sha256"]) != (
        42, weights["SniperNWD"], weights["T0_640"],
    ) or (settings["budget"], settings["crop_side"], dota.VISDRONE_VEHICLES) != (4, 320, {3, 4, 5, 8}):
        raise ValueError("The DOTA benchmark requires the frozen seed-42 Route B protocol")
    route = frozen[ROUTES[7].name]
    configs = {dota.RB8_C640_K4.name: route, dota.RB8_C640_K8.name: replace(
        route, tau_by_budget=dict(route.tau_by_budget or {}) | {8: 0.20})}
    methods = (dota.FULL_640, dota.FULL_1280, dota.RB8_C640_K4, dota.RB8_C640_K8, dota.FULL_SAHI)
    cohort = dota.load_cohort(args.dota_root or dota.DATA_ROOT)
    reference = read_json(ROOT / "runs/route_b/cross_dataset_dota/dota_2k4k_summary.json")
    if [item.path.name for item in cohort] != reference["images"] or digest != reference["frozen_sha256"]:
        raise ValueError("DOTA cohort or model freeze differs from the published transfer experiment")
    pipeline = dota.DotaPipeline(settings)
    benchmark = dota.Benchmark(pipeline, configs)
    per_image = []
    prediction_lists = defaultdict(list)
    for index, item in enumerate(cohort, 1):
        pixels = dota._decode(item)
        scout, _ = pipeline.infer_frame_input(pixels, "T0_640", 512, "scout", None, None,
                                               cap=settings["predict"]["max_det"])
        working = [row for row in dota.remap_vehicles(dota._rows(scout[:settings["base_cap"]]))
                   if row["confidence"] >= dota.SCORE_THRESHOLD]
        matches = dota.ImageMatches(working, item.boxes)
        _, hits = matches.match(dota.AP_IOUS[0])
        missed = item.boxes[matches.gt_tiny & ~hits]
        details = {}
        for method, label in zip(methods, METHOD_LABELS, strict=True):
            calls = []
            output, _ = benchmark.predict(pixels, (method,), defaultdict(float), calls)
            result = output[method.name]
            prediction_lists[label].append(result.rows)
            window_count = len(result.windows)
            covered = 0
            if window_count and len(missed):
                overlap = dota._intersection(missed, np.asarray(result.windows, dtype=float))
                covered = int(np.count_nonzero(overlap.max(axis=1) >= 0.5 * dota._areas(missed)))
            ratio = window_count * 640**2 / prod(item.shape) if window_count else float(method == dota.FULL_1280)
            details[label] = dict(windows=window_count, covered=covered, highres_pixel_ratio=ratio,
                                  gflops=forward_cost(pipeline, calls))
        per_image.append(dict(file_name=item.path.name, long_side=max(item.shape), tiny_gt=int(matches.gt_tiny.sum()),
                              scout_missed=len(missed), methods=details))
        print(f"DOTA image {index}/{len(cohort)}: {item.path.name}", flush=True)

    rows, tier_counts = [], {}
    tiers = (("Mid-Res (1600-2499 px)", 1600, 2499), ("Ultra-Res (2500-4500 px)", 2500, 4500),
             ("Overall", 1600, 4500))
    for tier, lower, upper in tiers:
        indices = [i for i, record in enumerate(per_image) if lower <= record["long_side"] <= upper]
        subset = [per_image[i] for i in indices]
        if not subset:
            raise ValueError(f"Empty DOTA tier: {tier}")
        counts = dict(images=len(subset), tiny_gt=sum(record["tiny_gt"] for record in subset),
                      scout_missed=sum(record["scout_missed"] for record in subset))
        tier_counts[tier] = counts
        print(f"{tier}: {counts['images']} images, {counts['tiny_gt']} tiny vehicles", flush=True)
        for method in METHOD_LABELS:
            stats = [record["methods"][method] for record in subset]
            metrics = dota.evaluate_vehicles([prediction_lists[method][i] for i in indices],
                                             [cohort[i].boxes for i in indices])
            if metrics["tiny_gt_count"] != counts["tiny_gt"]:
                raise ValueError(f"Inconsistent tiny GT count for {tier}")
            missed = counts["scout_missed"]
            rows.append(dict(tier=tier, method=method, images=counts["images"], tiny_gt=counts["tiny_gt"],
                             mean_long_side=mean(record["long_side"] for record in subset),
                             windows=mean(row["windows"] for row in stats),
                             coverage=sum(row["covered"] for row in stats) / missed if missed else None,
                             **{key: metrics[key] for key in ("all_ap50_95", "tiny_ap50_95", "tiny_ap50", "tiny_recall")},
                             highres_pixel_ratio=mean(row["highres_pixel_ratio"] for row in stats),
                             gflops=mean(row["gflops"] for row in stats)))
    _check_freeze_unchanged(lock, digest)
    publish("dota_resolution_stratified", rows, dataset="DOTA-v1.0 validation", counts=tier_counts,
            per_image=per_image, highres_pixel_ratio=PIXEL_RATIO, route_b_freeze_sha256=digest,
            weights_sha256=weights, sniper_seed=42, environment=_environment(pipeline),
            full_1280_checkpoint="T0_640", work_conf=dota.SCORE_THRESHOLD, work_iou=0.50,
            tiny_native_hbb_area_max=dota.TINY_AREA, coverage_min_target_fraction=0.50,
            gflops="Mean actual network forward shapes over every image in the tier; excludes coverage-only Scout replay.")


def packed_locals(pipeline, pixels, route, windows, calls):
    """Keep the DOTA first-four/next-four layout and pad incomplete canvases to 960."""
    import numpy as np
    from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
    from run_route_b_final_benchmark import TILES

    cfg = pipeline.cfg
    local = []
    for start in range(0, len(windows), 4):
        canvas, layout = pack_windows_canvas(pixels, windows[start:start + 4], tile_px=TILES[route.mode],
                                             gutter_px=cfg["gutter_px"])
        height, width = canvas.shape[:2]
        if (height, width) != (960, 960):
            canvas = np.pad(canvas, ((0, 960 - height), (0, 960 - width), (0, 0)), constant_values=114)
        packed = pipeline.forward(canvas, route.sniper, 960, "sniper", cap=cfg["canvas_cap"],
                                  decoded=True, dense=False, trace=calls)
        decoded = unpack_canvas_detections(packed.rows, layout, gutter_tol_px=cfg["gutter_tol_px"])
        local.extend(rows[:cfg["window_cap"]] for rows in decoded)
    return local


def frozen_refinement(state):
    import run_revision_experiments as revision

    path = revision.FROZEN_REFINE
    report = read_json(path)
    protocol = report["protocol"]
    verified = state.protocol()
    if any(protocol[key] != value for key, value in verified.items()) or protocol["split"] != "clean_100":
        raise ValueError(f"Refinement freeze has different model provenance: {path}")
    winner = revision._select_refinement(report["trials"]) or revision._select_tradeoff_refinement(report["trials"])
    if winner is None or winner != report["winner"]:
        raise ValueError(f"Refinement winner differs from the frozen trials: {path}")
    return winner, sha256(path)


def run_visdrone(args, *, sweep, failures):
    import numpy as np
    import benchmark_controlled_fusion_and_testdev as controlled
    import run_revision_experiments as revision
    from map_yolo.benchmark_windows import sahi_windows
    from map_yolo.ctcf_fusion import fuse_ctcf
    from run_route_b_final_benchmark import ROUTES, _environment, _rows

    state = revision.Revision(args)
    gt, path, source = state.split("official_val")
    official = read_json(FINAL / "official_val_summary.json")
    if (official["frozen_sha256"], official["annotations_sha256"]) != (state.digest, source["annotations_sha256"]):
        raise ValueError("Official validation inputs differ from the published frozen evaluation")
    settings = dict(state.settings)
    if args.device:
        settings["device"] = args.device
    pipeline = controlled.ControlledPipeline(settings)
    route = ROUTES[7]
    config = state.configs[route.name]
    if (settings["crop_side"], settings["budget"], config.tau_by_budget[4], config.temperature, config.eta,
            config.match_conf, config.match_iou) != (320, 4, 0.20, 1.0, 1.0, 0.25, 0.50):
        raise ValueError("Unexpected VisDrone RB8 settings or CTCF working point")
    config = replace(config, tau_by_budget={budget: 0.20 for budget in BUDGETS if budget})
    scorer = controlled.FinalQuality(gt, settings, config)
    if failures:
        winner, refine_digest = frozen_refinement(state)
        refine = replace(config, refine_iou=winner["refine_iou"], refine_conf_margin=winner["refine_conf_margin"])
    selector = controlled.ControlledPipeline(dict(settings, budget=max(BUDGETS))) if sweep else pipeline
    requested = BUDGETS if sweep else (4,)
    predictions, windows_by_k, costs = defaultdict(dict), defaultdict(dict), defaultdict(list)
    failure_inputs = {}
    for index, image in enumerate(gt["images"], 1):
        identity = image["id"]
        pixels = controlled._decode(gt, image)
        shape = pixels.shape[:2]
        trace = controlled.TimingTrace([], None)
        scout = pipeline.forward(pixels, route.scout, route.size, "scout", cap=settings["predict"]["max_det"],
                                 decoded=True, dense=False, semantic=True, trace=trace)
        base = _rows(scout.rows[:settings["base_cap"]])
        scout_cost = forward_cost(pipeline, trace.calls) if sweep else None
        ref = pipeline.forward(pixels, controlled.REF.scout, controlled.REF.size, "baseline",
                               cap=settings["predict"]["max_det"], decoded=True, dense=False)
        outputs = {"Full-512": base, "Full-1280": _rows(ref.rows[:config.max_det])}
        boxes, reference_side = selector._reliable(scout.rows, shape, None)
        selected = tuple(selector._select(route, shape, scout.rows, scout.p_obj, boxes, reference_side, None, None))
        rank = selected
        limit = max(requested)
        if len(rank) < limit:
            fallback_budget = limit + len(rank) if sweep else limit
            grid, _ = sahi_windows(shape, side=settings["crop_side"], overlap=settings["sahi_overlap"],
                                   budget=fallback_budget)
            rank = tuple(dict.fromkeys((*rank, *grid)))[:limit]
        if len(rank) < limit:
            raise ValueError(f"{image['file_name']} has only {len(rank)} distinct windows for K={limit}")

        first_canvas = None
        for budget in requested:
            windows = windows_by_k[budget][identity] = rank[:budget]
            if budget == 0:
                costs[budget].append(scout_cost)
                continue
            trace = controlled.TimingTrace([], None)
            if budget <= 4:
                local = packed_locals(pipeline, pixels, route, windows, trace)
                if budget == 4:
                    first_canvas = (local, list(trace.calls))
            else:
                first_rows, first_calls = first_canvas
                trace.calls.extend(first_calls)
                local = first_rows + packed_locals(pipeline, pixels, route, windows[4:], trace)
            outputs[budget, "CTCF"] = fuse_ctcf(base, local, windows, shape, budget=budget, config=config)
            if sweep:
                outputs[budget, "NMS"] = controlled.fuse_sahi_nms(base, local, iou_thr=0.50, max_det=config.max_det)
                costs[budget].append(scout_cost + forward_cost(pipeline, trace.calls))
            if failures and budget == 4:
                outputs["RB8_CTCF_Refine"] = fuse_ctcf(base, local, windows, shape, budget=4, config=refine)
                failure_inputs[identity] = p3_window_evidence(scout.p_obj, shape, windows, selected)

        excluded = scorer.excluded_boxes(identity, controlled.FrameCache(shape, outputs, {}, {}, {}))
        for method, rows in outputs.items():
            boxes = [(*row["xyxy"], row["confidence"], row["class_id"]) for row in rows
                     if tuple(row["xyxy"]) not in excluded]
            predictions[method][identity] = np.asarray(boxes, dtype=float).reshape(-1, 6)
        if index % 25 == 0 or index == len(gt["images"]):
            print(f"VisDrone image {index}/{len(gt['images'])}", flush=True)

    environment = _environment(pipeline)
    state.verify(path, source["annotations_sha256"])
    if failures and sha256(revision.FROZEN_REFINE) != refine_digest:
        raise ValueError("The refinement freeze changed during inference")
    if sweep:
        score_budget(gt, scorer, predictions, windows_by_k, costs, config, source, state, environment)
    if failures:
        mine_failures(gt, scorer, predictions, windows_by_k[4], failure_inputs,
                      state.protocol(source=source, refinement_sha256=refine_digest), winner, environment)


def score_budget(gt, scorer, predictions, windows, costs, config, source, state, environment):
    from benchmark_controlled_fusion_and_testdev import _group_predictions
    from run_revision_experiments import _quality
    from run_route_b_final_benchmark import RANGES

    scout = _group_predictions(predictions["Full-512"], scorer)
    scout_hits = scorer.tiny_hits(scout)
    reference = _group_predictions(predictions["Full-1280"], scorer)
    points = scorer._point_by_band(scorer._point(reference, RANGES))
    fp_budget = {band: points[band]["fp_per_image"] for band in ("tiny", "all")}
    zero, _ = _quality(scorer, scout, scout_hits, fp_budget)
    rows, coverage_counts = [], {}
    for budget in BUDGETS:
        covered = scorer.coverage(windows[budget], scout_hits, state.settings["coverage_fraction"])
        coverage_counts[budget] = covered
        ratio = mean(budget * 320**2 / (image["height"] * image["width"]) for image in gt["images"])
        for fusion in ("CTCF", "NMS"):
            quality = zero
            if budget:
                grouped = _group_predictions(predictions[budget, fusion], scorer)
                quality, _ = _quality(scorer, grouped, scout_hits, fp_budget)
            rows.append(dict(K=budget, fusion=fusion, coverage=covered["rate"], **quality,
                             highres_pixel_ratio=ratio, est_gflops=mean(costs[budget])))
        print(f"Scored both fusions at K={budget}", flush=True)
    publish("k_budget_sensitivity", rows, protocol=state.protocol(source=source), environment=environment,
            scout="T0_640@512 (Full-512)", sniper_seed=42, ctcf=asdict(config), nms_iou=0.50,
            coverage=coverage_counts, coverage_min_target_fraction=state.settings["coverage_fraction"],
            zero_budget="Shared Scout-only control; fusion bypassed.", iso_fp_reference_fp_per_image=fp_budget,
            iso_fp_reference=FULL_1280,
            highres_pixel_ratio="Mean over all frames of K * 320 * 320 / (native height * width); nominal area without union clipping.",
            canvas_policy="One 960-square canvas for K=1/2/4, two for K=6/8. Empty slots use padding value 114.",
            est_gflops="Mean FLOP-counter network forward cost per image, including Scout and all active canvases.")


def p3_window_evidence(p_obj, shape, windows, selected):
    import numpy as np

    height, width = shape
    grid_h, grid_w = p_obj.shape
    x = (np.arange(grid_w) + 0.5) * width / grid_w
    y = (np.arange(grid_h) + 0.5) * height / grid_h
    frame_mean = float(p_obj.mean())
    return [dict(xyxy=window, selector="P3" if window in selected else "SAHI fallback",
                 p3_mean=float(p_obj[np.ix_((y >= top) & (y < bottom), (x >= left) & (x < right))].mean()),
                 p3_frame_mean=frame_mean)
            for window in windows for left, top, right, bottom in (window,)]


def working_diagnostics(scorer, by_image):
    from benchmark_controlled_fusion_and_testdev import _group_predictions
    from map_yolo.scale_metrics import _xyxy
    from run_route_b_final_benchmark import RANGES

    grouped = _group_predictions(by_image, scorer)
    point = scorer._point(grouped, RANGES[:2])
    diagnostics = defaultdict(lambda: {"all": dict(matches={}, fp=[], ignored=0),
                                       "tiny": dict(matches={}, fp=[], ignored=0)})
    for entry in point.evalImgs:
        if entry is None:
            continue
        band = "tiny" if entry["aRng"] == RANGES[1] else "all"
        frame = diagnostics[entry["image_id"]][band]
        for det_id, target, ignored in zip(entry["dtIds"], entry["dtMatches"][0], entry["dtIgnore"][0], strict=True):
            if ignored:
                frame["ignored"] += 1
                continue
            det = point.cocoDt.anns[det_id]
            record = dict(xyxy=_xyxy(det["bbox"]), confidence=det["score"], category_id=det["category_id"])
            if target:
                frame["matches"][int(target)] = record
            else:
                frame["fp"].append(record)
    return diagnostics, scorer._point_by_band(point)["all"]


def select_distinct_cases(candidates):
    """Use ranked candidates and reassign shared frames when a category needs one."""
    ranked = {kind: sorted(entries, key=lambda candidate: (candidate[0], -candidate[1]), reverse=True)
              for kind, entries in candidates.items()}
    owners, selected = {}, {}

    def assign(kind, seen):
        for _, identity, detail in ranked[kind]:
            if identity in seen:
                continue
            seen.add(identity)
            if identity not in owners or assign(owners[identity], seen):
                owners[identity] = kind
                selected[kind] = identity, detail
                return True
        return False

    for kind in sorted(ranked, key=lambda key: (len(ranked[key]), key), reverse=True):
        if not assign(kind, set()):
            raise ValueError(f"No distinct frame for {kind}; candidate counts: "
                             f"{ {key: len(rows) for key, rows in ranked.items()} }")
    return selected


def mine_failures(gt, scorer, predictions, windows, p3, protocol, winner, environment):
    import numpy as np
    from map_yolo.evaluation import _iou
    from map_yolo.scale_metrics import _xyxy
    from study_multires import coverage

    methods = {name: predictions[name] for name in ("Full-512", "Full-1280", "RB8_CTCF_Refine")}
    methods["RB8_CTCF"] = predictions[4, "CTCF"]
    evidence, working_point = {}, {}
    for name, output in methods.items():
        evidence[name], working_point[name] = working_diagnostics(scorer, output)
    annotations = defaultdict(list)
    for ann in scorer.truth.anns.values():
        annotations[ann["image_id"]].append(ann)
    images = {row["id"]: row for row in gt["images"]}
    kinds = ("scout_disappearance", "p3_background_clutter", "k4_budget_overflow",
             "tiny_crowding", "refine_boundary_shift", "full1280_wins")
    candidates = {kind: [] for kind in kinds}
    work_conf, match_iou = scorer.fusion.match_conf, scorer.fusion.match_iou

    for identity in sorted(images):
        targets = {ann["id"]: ann for ann in scorer.tiny.get(identity, ())}
        target_ids = set(targets)
        frame = {name: rows[identity] for name, rows in evidence.items()}
        scout, rb8, refine = ({key: det for key, det in frame[name]["all"]["matches"].items() if key in target_ids}
                              for name in ("Full-512", "RB8_CTCF", "RB8_CTCF_Refine"))
        missed = target_ids - scout.keys()
        missed_rb8 = target_ids - rb8.keys()
        fraction = scorer.cfg["coverage_fraction"]
        covered = {key for key, flag in zip(targets, coverage(list(targets.values()), windows[identity], fraction),
                                            strict=True) if flag}
        still_missed = missed & missed_rb8
        inside = still_missed & covered
        outside = still_missed - covered

        for window_index, (left, top, right, bottom) in enumerate(windows[identity]):
            window = windows[identity][window_index]
            surviving_misses = [key for key in sorted(inside) if coverage([targets[key]], (window,), fraction)[0]]
            margin = max(right - left, bottom - top) / 4
            neighboring_misses = []
            for key in sorted(outside):
                x, y, w, h = targets[key]["bbox"]
                if left - margin <= x + w / 2 <= right + margin and top - margin <= y + h / 2 <= bottom + margin:
                    neighboring_misses.append(key)
            if surviving_misses and neighboring_misses:
                candidates[kinds[0]].append(((len(surviving_misses) + len(neighboring_misses), len(surviving_misses)),
                                              identity, dict(highlight_gt_ids=surviving_misses + neighboring_misses,
                                                             focus_window=window_index, covered_missed=len(surviving_misses),
                                                             neighboring_uncovered_missed=len(neighboring_misses))))

        scout_geometries = {(tuple(row[:4]), int(row[5]) + 1) for row in methods["Full-512"][identity]
                            if row[4] >= work_conf}
        for index, window in enumerate(p3[identity]):
            coords = window["xyxy"]
            if (window["selector"] != "P3" or window["p3_mean"] <= window["p3_frame_mean"]
                    or coverage(annotations[identity], (coords,), fraction).any()):
                continue
            crop_fp = []
            for det in frame["RB8_CTCF"]["all"]["fp"]:
                left, top, right, bottom = det["xyxy"]
                x, y = (left + right) / 2, (top + bottom) / 2
                if (coords[0] <= x < coords[2] and coords[1] <= y < coords[3]
                        and (det["xyxy"], det["category_id"]) not in scout_geometries):
                    crop_fp.append(det)
            if crop_fp:
                score = window["p3_mean"] - window["p3_frame_mean"]
                candidates[kinds[1]].append(((score, len(crop_fp)), identity,
                                              dict(highlight_gt_ids=[], highlight_predictions=crop_fp,
                                                   focus_window=index, added_false_positives=len(crop_fp))))

        if len(outside) >= 2:
            candidates[kinds[2]].append(((len(outside), len(targets)), identity,
                                          dict(highlight_gt_ids=sorted(outside), outside_missed=len(outside))))
        if inside and len(targets) >= 2:
            keys = list(targets)
            coords = np.asarray([_xyxy(targets[key]["bbox"]) for key in keys])
            overlap = (np.minimum(coords[:, None, 2:], coords[None, :, 2:]) >
                       np.maximum(coords[:, None, :2], coords[None, :, :2])).all(axis=2)
            np.fill_diagonal(overlap, False)
            crowded = [key for key, flag in zip(keys, overlap.any(axis=1), strict=True) if flag and key in inside]
            if crowded:
                candidates[kinds[3]].append(((len(crowded), len(targets)), identity,
                                              dict(highlight_gt_ids=sorted(crowded), overlapping_missed=len(crowded))))

        lost = (scout.keys() & rb8.keys()) - refine.keys()
        shifts = []
        for key in sorted(lost):
            target = _xyxy(targets[key]["bbox"])
            old = rb8[key]
            if old["xyxy"] != scout[key]["xyxy"]:
                continue
            peers = [tuple(row[:4]) for row in methods["RB8_CTCF_Refine"][identity]
                     if row[4] == old["confidence"] and int(row[5]) + 1 == old["category_id"]]
            if len(peers) != 1 or peers[0] == old["xyxy"]:
                continue
            after = peers[0]
            before_iou, after_iou = _iou(old["xyxy"], target), _iou(after, target)
            if before_iou >= match_iou and _iou(old["xyxy"], after) >= winner["refine_iou"] - 1e-9:
                shifts.append(dict(gt_id=key, before=old["xyxy"], after=after, before_iou=before_iou,
                                   after_iou=after_iou, confidence=old["confidence"]))
        if shifts:
            shifts.sort(key=lambda row: (row["after_iou"] >= match_iou, row["after_iou"], row["gt_id"]))
            crossings = sum(row["after_iou"] < match_iou for row in shifts)
            candidates[kinds[4]].append(((crossings, len(shifts), len(lost)), identity,
                                          dict(highlight_gt_ids=[row["gt_id"] for row in shifts],
                                               lost=len(lost), shifts=shifts)))

        full = frame["Full-1280"]["tiny"]["matches"]
        rb8_tiny = frame["RB8_CTCF"]["tiny"]["matches"]
        gain = len(full) - len(rb8_tiny)
        if gain > 0:
            candidates[kinds[5]].append(((gain, len(full)), identity,
                                          dict(highlight_gt_ids=sorted(full.keys() - rb8_tiny.keys()), tiny_tp_gain=gain)))

    chosen = select_distinct_cases(candidates)
    cases = []
    for kind in kinds:
        identity, detail = chosen[kind]
        image = images[identity]
        targets = annotations[identity]
        ground_truth = [dict(id=ann["id"], category_id=ann["category_id"], xyxy=_xyxy(ann["bbox"]),
                             tiny=ann["id"] in scorer.tiny_ids, ignored=bool(ann["iscrowd"])) for ann in targets]
        per_method = {}
        for name, output in methods.items():
            frame = evidence[name][identity]
            tiny = frame["tiny"]
            gt_counts = {"all": sum(not row["ignored"] for row in ground_truth),
                         "tiny": sum(row["tiny"] for row in ground_truth)}
            counts = {band: dict(tp=len(data["matches"]), fp=len(data["fp"]),
                                 fn=gt_counts[band] - len(data["matches"]), ignored=data["ignored"])
                      for band, data in frame.items()}
            per_method[name] = dict(counts=counts, tiny_recall=(len(tiny["matches"]) / gt_counts["tiny"]
                                                               if gt_counts["tiny"] else None),
                                    tiny_tp_gt_ids=sorted(tiny["matches"]),
                                    tiny_tp_gt_ids_all_area=sorted(frame["all"]["matches"].keys() & scorer.tiny_ids),
                                    false_positive_boxes=frame["all"]["fp"], tiny_matches=tiny["matches"],
                                    predictions=[dict(xyxy=row[:4], confidence=row[4], category_id=int(row[5]) + 1)
                                                 for row in output[identity].tolist()])
        cases.append(dict(case=kind, image_id=identity, file_name=image["file_name"], width=image["width"],
                          height=image["height"], windows=p3[identity], ground_truth=ground_truth,
                          ignored_regions=[_xyxy(row["bbox"]) for row in scorer.ignore_regions.get(identity, ())],
                          methods=per_method, **detail))
    write_json("failure_cases_manifest", dict(protocol=protocol, environment=environment,
                                              working_conf=work_conf, match_iou=match_iou,
                                              route="Published RB8, K=4, 320 px selector, pack960",
                                              refinement=dict(iou=winner["refine_iou"], margin=winner["refine_conf_margin"]),
                                              policy="Rank descriptive cases on official_val with frozen methods. "
                                                     "Coverage and Scout-ID loss use all-area matches restricted to tiny GT, "
                                                     "while tiny-band counts use COCO tiny-area matching. "
                                                     "Listed predictions exclude the protocol's ignored regions. "
                                                     "The clutter label uses P3 and checked annotations.",
                                              candidate_frames={kind: len({row[1] for row in entries})
                                                                for kind, entries in candidates.items()},
                                              working_point_metrics=working_point, cases=cases))


class CheckpointShapes(pickle.Unpickler):
    """Read tensor shapes from the trusted frozen checkpoint without loading weights or code."""

    @staticmethod
    def tensor(_storage, _offset, shape, _stride, *_state):
        return tuple(shape)

    @staticmethod
    def parameter(shape, *_state):
        return tuple(shape)

    def persistent_load(self, identifier):
        if identifier[0] != "storage":
            raise ValueError(f"Unexpected checkpoint persistent record: {identifier[0]}")
        return None

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if module in ("__builtin__", "builtins") and name == "set":
            return set
        if module == "torch" and name == "Size":
            return tuple
        if module == "torch" and name.endswith("Storage"):
            return type(name, (), {})
        if module == "torch._utils":
            if name in ("_rebuild_tensor", "_rebuild_tensor_v2", "_rebuild_tensor_v3"):
                return self.tensor
            if name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
                return self.parameter
        if module.startswith(("torch.nn.modules.", "ultralytics.nn.")):
            return type(name, (), {})
        raise ValueError(f"Unsupported checkpoint type {module}.{name}")


def checkpoint_parameters(path, expected_sha):
    if sha256(path) != expected_sha:
        raise ValueError(f"Unexpected frozen checkpoint hash: {path}")
    with zipfile.ZipFile(path) as archive:
        member, = (info for info in archive.infolist() if info.filename.endswith("/data.pkl"))
        with archive.open(member) as stream:
            checkpoint = CheckpointShapes(stream).load()
    model = checkpoint.get("ema") or checkpoint["model"]
    if type(model).__name__ != "DetectionModel":
        raise ValueError(f"Expected a YOLO DetectionModel in {path}")
    queue = [model]
    layers, params = set(), {}
    while queue:
        layer = queue.pop()
        if id(layer) in layers:
            continue
        layers.add(id(layer))
        queue.extend(child for child in layer._modules.values() if child is not None)
        params.update((id(shape), shape) for shape in layer._parameters.values() if shape is not None)
    count = sum(prod(shape) for shape in params.values())
    if count <= 0:
        raise ValueError(f"Empty parameter tree: {path}")
    return count


def jpeg_shape(path):
    """Read native dimensions from an official JPEG header without decoding pixels."""
    with path.open("rb") as stream:
        if stream.read(2) != b"\xff\xd8":
            raise ValueError(f"Invalid JPEG: {path}")
        while stream.read(1) == b"\xff":
            marker = stream.read(1)
            while marker == b"\xff":
                marker = stream.read(1)
            if not marker or marker in (b"\xd9", b"\xda"):
                break
            code = marker[0]
            length = int.from_bytes(stream.read(2), "big")
            if length < 2:
                break
            if 0xC0 <= code <= 0xCF and code not in (0xC4, 0xC8, 0xCC):
                header = stream.read(5)
                height = int.from_bytes(header[1:3], "big")
                width = int.from_bytes(header[3:5], "big")
                if len(header) == 5 and min(height, width) > 0:
                    return height, width
                break
            stream.seek(length - 2, 1)
    raise ValueError(f"No JPEG size marker in {path}")


def audit_shapes(path, protocol, *, names_sha=None, image_root=None):
    try:
        digest = sha256(path)
    except (FileNotFoundError, PermissionError):
        if names_sha is None:
            raise
        image_root = image_root or Path(protocol["image_root"])
        images = sorted(p for p in image_root.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
        names = [image.name for image in images]
        shapes = [jpeg_shape(image) for image in images]
        source = "Frozen official JPEG manifest and native JPEG dimension headers"
    else:
        if digest != protocol["annotations_sha256"]:
            raise ValueError(f"Annotation hash differs from the frozen metrics: {path}")
        images = read_json(path)["images"]
        names = [image["file_name"] for image in images]
        shapes = [(image["height"], image["width"]) for image in images]
        source = str(path.relative_to(ROOT))
    if len(names) != protocol["image_count"] or len(set(names)) != len(names):
        raise ValueError(f"Image dimensions do not match the frozen count for {path}")
    if names_sha and hashlib.sha256("\n".join(sorted(names)).encode("utf-8")).hexdigest() != names_sha:
        raise ValueError("Official image filenames differ from frozen membership")
    return shapes, source


def verified_csv(path, records, key_fields, fields):
    index = {tuple(str(row[k]) for k in key_fields): row for row in records}
    rows = read_csv(path)
    if len(index) != len(rows) or len({tuple(row[k] for k in key_fields) for row in rows}) != len(rows):
        raise ValueError(f"Frozen CSV and JSON have different row counts or duplicate keys: {path}")
    for row in rows:
        record = index[tuple(row[k] for k in key_fields)]
        for key in fields:
            raw, value = row.get(key, ""), record.get(key)
            if value is not None and isinstance(value, (int, float)):
                equal = bool(raw) and isclose(float(raw), value, rel_tol=1e-12, abs_tol=1e-12)
            else:
                equal = raw == ("" if value is None else str(value))
            if not equal:
                raise ValueError(f"Frozen CSV/JSON mismatch in {path}, {row['method']}, {key}")
    return rows


def pixel_allocation(shapes, method, mode, size, windows, locked_count, crop_side, grid_side, overlap):
    if mode == "full_grid_640":
        step = round(grid_side * (1 - overlap))
        grids = [(1 + ceil(max(0, h - grid_side) / step)) * (1 + ceil(max(0, w - grid_side) / step))
                 for h, w in shapes]
        inferred = mean(grids)
        if windows is not None and not isclose(windows, inferred, rel_tol=1e-12):
            raise ValueError(f"Reconstructed full-grid windows differ from frozen count for {method}")
        return inferred, mean(count * grid_side**2 / (h * w) for count, (h, w) in zip(grids, shapes, strict=True))
    if mode:
        if windows is not None and windows != locked_count:
            raise ValueError(f"Non-constant window count in {method}; per-frame windows are required")
        return locked_count, mean(locked_count * crop_side**2 / (h * w) for h, w in shapes)
    return 0, float(size == 1280)


def latency_breakdown(trials):
    components = defaultdict(list)
    for trial in trials:
        stages = trial["stages"]
        grouped = {group: sum(stages.get(key, 0.0) for key in members)
                   for group, members in STAGE_GROUPS.items()}
        residual = trial["e2e_ms"] - sum(grouped.values())
        if residual < -1e-6:
            raise ValueError("Profile stages exceed measured end-to-end time")
        grouped["other_overhead_ms"] = max(0.0, residual)
        for key, value in grouped.items():
            components[key].append(value)
    return {key: mean(values) for key, values in components.items()}


def audit_missing_points(args):
    """Opt-in forward-only replay for revised variants whose logs omit all-area counts."""
    import run_revision_experiments as revision
    from benchmark_controlled_fusion_and_testdev import _group_predictions
    from run_route_b_final_benchmark import RANGES

    state = revision.Revision(args)
    winner, digest = frozen_refinement(state)
    choices = (("CTCF_Refine", winner["refine_iou"], winner["refine_conf_margin"]),)
    groups = tuple(replace(group, variants=("CTCF_Refine",)) for group in revision.REPLAY_GROUPS)
    configs = revision._refine_configs(state.configs, groups, choices)
    settings = dict(state.settings)
    if args.device:
        settings["device"] = args.device
    results = {}
    for split in ("official_val", "test-dev"):
        gt, path, source = state.split(split)
        scorer, outputs, *_ = revision._predict(gt, settings, (), groups, state.configs, refinements=configs)
        for method, predictions in outputs.items():
            point = scorer._point(_group_predictions(predictions, scorer), RANGES[:1])
            results[split, method] = scorer._point_by_band(point)["all"]
        state.verify(path, source["annotations_sha256"])
    if sha256(revision.FROZEN_REFINE) != digest:
        raise ValueError("The refinement freeze changed during the working-point replay")
    return results


def run_audit(args):
    frozen_path = FINAL / "frozen-route-b-final.json"
    frozen, digest = read_json(frozen_path), sha256(frozen_path)
    settings = frozen["settings"]
    clean_path = FINAL / "clean_100_ablation.json"
    if sha256(clean_path) != frozen["selection_sha256"]:
        raise ValueError("The frozen Route B selection report changed")
    clean = read_json(clean_path)
    official_path = FINAL / "official_val_summary.json"
    controlled_path = FINAL / "controlled_fusion_val.json"
    testdev_path = FINAL / "frozen_testdev_summary.json"
    timing_path = FINAL / "frozen_testdev_timing.json"
    cuda_path = FINAL / "cudagraph_timing.json"
    refine_path = REVISION / "ctcf_refine_summary.json"
    official, controlled, testdev, timing, cuda, refine = map(
        read_json, (official_path, controlled_path, testdev_path, timing_path, cuda_path, refine_path))
    locked_refine = REVISION / "frozen-ctcf-refine.json"
    if (any(report["protocol"]["route_b_freeze_sha256"] != digest for report in (controlled, testdev, timing))
            or any(report["frozen_sha256"] != digest for report in (official, cuda))
            or any(data["protocol"]["route_b_freeze_sha256"] != digest
                   or data["protocol"]["refinement_sha256"] != sha256(locked_refine)
                   for data in refine["splits"].values())):
        raise ValueError("One or more source logs reference a different model or refinement freeze")
    if any((item["protocol"]["confidence"], item["protocol"]["iou"]) != (0.25, 0.50)
           for item in (controlled, testdev)) or (settings["fusion"]["match_conf"],
                                                         settings["fusion"]["match_iou"]) != (0.25, 0.50):
        raise ValueError("Unexpected working point in the audit sources")
    if official["annotations_sha256"] != controlled["protocol"]["annotations_sha256"]:
        raise ValueError("Official and controlled validation used different annotations")
    if testdev["protocol"]["annotations_sha256"] != timing["protocol"]["annotations_sha256"]:
        raise ValueError("Test-dev quality and timing used different annotations")

    shape, dimension_source = {}, {}
    shape["official_val"], dimension_source["official_val"] = audit_shapes(
        OFFICIAL_GT, controlled["protocol"], names_sha=clean["cohort"]["official_names_sha256"],
        image_root=args.official_image_root)
    shape["test-dev"], dimension_source["test-dev"] = audit_shapes(TESTDEV_GT, testdev["protocol"])
    weight_paths = settings["weights"] | {"T0_1280": str(args.t0_1280_weights)}
    weight_hashes = settings["weights_sha256"] | {"T0_1280": controlled["protocol"]["t0_1280"]["checkpoint_sha256"]}
    params = {name: checkpoint_parameters(ROOT / path, weight_hashes[name]) for name, path in weight_paths.items()}

    metric_keys = ("all_ap50_95", "tiny_ap50_95", "tiny_ap50", "tiny_recall")
    point_keys = ("true_positives", "false_positives", "false_negatives", "precision", "recall")
    official_rows = []
    for name, record in official["methods"].items():
        bands = {f"{band}_{key}": val for band, data in record["quality"]["bands"].items()
                 for key, val in data.items()}
        coverage_fields = {f"coverage_{key}": val for key, val in (record.get("coverage") or {}).items()}
        official_rows.append(dict(record["method"], **bands, **coverage_fields, method=name))
    extra_quality = ("all_ap50", "regular_ap50_95", "tiny_precision")
    metric_fields = (*metric_keys, *extra_quality, *(f"all_{key}" for key in point_keys))
    official_csv = verified_csv(official_path.with_suffix(".csv"), official_rows, ("method",),
                                (*metric_fields, "coverage_mean_windows"))
    control_csv = verified_csv(controlled_path.with_suffix(".csv"), controlled["rows"], ("method",),
                               (*metric_fields, "mean_windows", "tiny_recall_at_tiny_fp_ref"))
    testdev_csv = verified_csv(testdev_path.with_suffix(".csv"), testdev["rows"], ("method",),
                               (*metric_fields, "mean_windows", "tiny_recall_at_tiny_fp_ref"))
    refine_csv = verified_csv(refine_path.with_suffix(".csv"), refine["rows"], ("split", "method"),
                              (*metric_keys, "recovered", "lost", "median_ms", "p90_ms"))
    time_fields = ("median_ms", "p90_ms", "gflops", "peak_allocated_mib", "samples")
    verified_csv(timing_path.with_suffix(".csv"), timing["rows"], ("method",), time_fields)
    cuda_rows = [dict(row, method=name, precision=precision) for precision, data in cuda["precisions"].items()
                 for name, row in data["methods"].items()]
    verified_csv(cuda_path.with_suffix(".csv"), cuda_rows, ("precision", "method"), time_fields)
    cuda_by_key = {(row["precision"], row["method"]): row for row in cuda_rows}
    testdev_times = {row["method"]: row for row in timing["rows"]}
    revision_times = {row["method"]: row for row in refine["timing"]["rows"]}
    controlled_index = {row["method"]: row for row in control_csv}
    official_index = {row["method"]: row for row in official_csv}
    testdev_index = {row["method"]: row for row in testdev_csv}
    revised_aliases = {"RB7_CTCF": "RB7_Sniper_pack672_CTCF", "RB8_CTCF": "G2_Sniper_p3_pack960_CTCF"}
    official_timing_aliases = {"G2_Sniper_p3_pack960_CTCF": ROUTE8, "RB7_CTCF": ROUTE7, "RB8_CTCF": ROUTE8}
    optional_points = audit_missing_points(args) if args.audit_eval_missing or args.stage == "all" else {}
    manifest = OUT / "failure_cases_manifest.json"
    if manifest.is_file():
        data = read_json(manifest)
        source = data["protocol"]
        if (source["route_b_freeze_sha256"] == digest and source["refinement_sha256"] == sha256(locked_refine)
                and source["source"]["annotations_sha256"] == official["annotations_sha256"]):
            optional_points.setdefault(("official_val", "RB8_CTCF_Refine"),
                                       data["working_point_metrics"]["RB8_CTCF_Refine"])

    def number(row, key):
        value = row.get(key)
        return float(value) if value not in (None, "") else None

    def working_metrics(row, source):
        tp, fp, fn = (number(row, f"all_{key}") for key in point_keys[:3])
        if tp is None:
            return dict(precision=None, recall=None, f1=None, tp=None, fp=None, fn=None,
                        working_point_source=None)
        return dict(precision=tp / (tp + fp) if tp + fp else None, recall=tp / (tp + fn) if tp + fn else None,
                    f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
                    tp=int(tp), fp=int(fp), fn=int(fn), working_point_source=source)

    def time_metrics(row, source, precision):
        if not row:
            return {}
        confidence = {cuda_path: cuda["conf"], timing_path: timing["protocol"]["confidence"],
                      refine_path: timing["protocol"]["confidence"]}[source]
        return dict(timing_source=source.relative_to(ROOT).as_posix(), timing_precision=precision,
                    timing_confidence=confidence,
                    fps=1000 / row["median_ms"], e2e_mean_ms=(mean(t["e2e_ms"] for t in row["trials"])
                                                              if row.get("trials") else None),
                    e2e_median_ms=row["median_ms"], e2e_p90_ms=row["p90_ms"], gflops=row["gflops"],
                    peak_vram_mib=row["peak_allocated_mib"], timing_samples=row["samples"],
                    **(latency_breakdown(row["trials"]) if row.get("trials") else {}))

    def allocation(row, method, split, protocol):
        mode = row.get("mode") or None
        scout = row.get("scout") or "T0_640"
        sniper = row.get("sniper") or None
        size = int(row.get("scout_size") or row.get("size") or 512)
        windows = number(row, "mean_windows")
        if windows is None:
            windows = number(row, "coverage_mean_windows")
        count, ratio = pixel_allocation(shape[split], method, mode, size, windows, settings["budget"],
                                        settings["crop_side"], protocol["grid_side"], protocol["overlap"])
        return dict(scout=scout, scout_size=size, sniper=sniper, mode=mode, mean_windows=count,
                    highres_pixel_ratio=ratio, yolo26n_params_m=params[scout] / 1e6,
                    sniper_params_m=params[sniper] / 1e6 if sniper else None,
                    unique_checkpoint_params_m=sum(params[model] for model in {m for m in (scout, sniper) if m}) / 1e6)

    rows = []
    for split, evidence, source, table in (
        ("official_val", "official_val", official_path, official_csv),
        ("official_val", "controlled_fusion", controlled_path, control_csv),
        ("test-dev", "frozen_testdev", testdev_path, testdev_csv),
        (None, "ctcf_refine", refine_path, refine_csv),
    ):
        for row in table:
            name = row["method"]
            part = split or row["split"]
            protocol = controlled["protocol"] if part == "official_val" else testdev["protocol"]
            audit = working_metrics(row, source.name)
            if evidence == "ctcf_refine" and name in revised_aliases:
                comparator = (controlled_index if part == "official_val" else testdev_index).get(revised_aliases[name])
                comparator_source = controlled_path if part == "official_val" else testdev_path
                if comparator is None and part == "official_val":
                    comparator = official_index.get(official_timing_aliases[name])
                    comparator_source = official_path
                if comparator and all(isclose(float(row[k]), float(comparator[k]), rel_tol=1e-10) for k in metric_keys):
                    audit = working_metrics(comparator, comparator_source.name)
            if (part, name) in optional_points:
                values = {f"all_{key}": value for key, value in optional_points[part, name].items()}
                audit = working_metrics(values, "Frozen refinement working-point replay")
            if part == "official_val":
                elapsed = time_metrics(cuda_by_key.get(("FP16", official_timing_aliases.get(name, name))), cuda_path, "FP16")
            elif evidence == "ctcf_refine":
                elapsed = time_metrics(revision_times.get(name), refine_path, "FP16")
            else:
                elapsed = time_metrics(testdev_times.get(name), timing_path, "FP16")
            iso = number(row, "iso_fp_tiny_recall_ref")
            if iso is None:
                iso = number(row, "tiny_recall_at_tiny_fp_ref")
            rows.append(dict(split=part, method=name, evidence=evidence, images=len(shape[part]),
                             **{key: number(row, key) for key in (*metric_keys, *extra_quality, "recovered", "lost")},
                             coverage=number(row, "coverage_rate"), iso_fp_tiny_recall_ref=iso,
                             **audit, **allocation(row, name, part, protocol), **elapsed))
    for row in cuda_rows:
        method = row["method"]
        mode = row["precision"]
        setup = cuda["precisions"][mode]["methods"][method]["method"]
        rows.append(dict(split="official_val", method=method, evidence="cudagraph_timing",
                         **allocation(setup, method, "official_val", controlled["protocol"]),
                         **time_metrics(row, cuda_path, mode)))
    files = (official_path, controlled_path, testdev_path, timing_path, cuda_path, refine_path)
    publish("complete_resource_and_metrics_audit", rows, working_conf=0.25, match_iou=0.50,
            frozen_sha256=digest, dimension_sources=dimension_source, highres_pixel_ratio=PIXEL_RATIO,
            params=params, weights_sha256=weight_hashes,
            parameter_scope="Actual checkpoint parameter shapes before deployment fusion; excludes buffers. "
                            "Unique weights count a shared Scout/Sniper checkpoint once.",
            fps="1000 / measured end-to-end median latency in ms",
            latency_stages="Mean of exclusive stage sums within each frozen trial; other_overhead_ms is the measured residual.",
            missing="Blank fields indicate unavailable metrics in the matching evaluation or timing cohort. "
                    "Use --audit-eval-missing for exact all-area working points of both refined routes.",
            source_sha256={path.relative_to(ROOT).as_posix(): sha256(path)
                           for file in files for path in (file, file.with_suffix(".csv"))})


ROBUST_MODELS = {"T0_512": "T0_512", "T6": "T6_env", "T2": "T2_tiny", "T9": "T9_envF",
                 "T8": "T8_dtab", "T10": "T10_tiny_assignment"}
ROBUST_CONDITIONS = (
    ("干净", "clean", "Clean Reference", "Clean"),
    ("低光照", "lowlight", "Synthetic Perturbations", "Low-Light"),
    ("阴影", "shadow", "Synthetic Perturbations", "Shadow"),
    ("雾霾", "haze", "Synthetic Perturbations", "Haze"),
    ("运动模糊", "motion_blur", "Synthetic Perturbations", "Motion Blur"),
    ("噪声", "noise", "Synthetic Perturbations", "Noise"),
    ("低对比度", "low_contrast", "Synthetic Perturbations", "Low Contrast"),
    ("部分遮挡", "occlusion", "Synthetic Perturbations", "Partial Occlusion"),
    ("最差合成环境", "worst", "Synthetic Perturbations", "Worst"),
    ("合成扰动平均", "mean_large_synthetic", "Synthetic Perturbations", "Mean"),
    ("自然低照度", "natural_lowlight", "Natural Conditions", "Low-Light"),
    ("自然遮挡 0", "natural_occlusion_0", "Natural Conditions", "Occlusion 0"),
    ("自然遮挡 1", "natural_occlusion_1", "Natural Conditions", "Occlusion 1"),
    ("自然遮挡 2", "natural_occlusion_2", "Natural Conditions", "Occlusion 2"),
)


def markdown_tables(report):
    tables, current = [], []
    for line in [*report.splitlines(), ""]:
        if line.lstrip().startswith("|"):
            current.append([cell.strip().replace("**", "") for cell in line.strip().strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    return tables


def robustness_summary(report_path):
    source = report_path.read_text(encoding="utf-8")
    tables = markdown_tables(source)
    main, = (table for table in tables if table[0][0] == "条件" and "T0_512" in table[0][1])
    correction, = (table for table in tables if table[0] == ["条件", "T9", "T10"])
    root = STAGE4 / "robustness"
    paths = {split: root / f"table-{split}.json" for split in ("official_val", "parameters")}
    frozen_tables = {split: read_json(path) for split, path in paths.items() if path.is_file()}
    summaries = {tag: read_json(path) for tag in ROBUST_MODELS.values()
                 if (path := root / f"{tag}-512/summary.json").is_file()}
    configs = {tag: read_json(path) for tag in ROBUST_MODELS.values()
               if (path := root / f"{tag}-512/config.json").is_file()}
    severity_text, = re.findall(r"固定强度 s=([\d.]+)", source)
    severity = float(severity_text)
    official_images, = map(int, re.findall(r"\*\*官方验证集\*\*（(\d+) 张", source))
    lowlight_images, = map(int, re.findall(r"自然低照度（(\d+) 张", source))
    for tag, config in configs.items():
        if (config["severity"], config["imgsz"], config["iou"]) != (severity, 512, 0.7):
            raise ValueError(f"Robustness configuration differs from the report for {tag}")
    rows = []

    def raw_summary(tag, split, key):
        if tag not in summaries:
            return None
        return summaries[tag][split][key]["0.25"]

    def regular_plus(entry):
        if "regular_plus" in entry:
            return entry["regular_plus"]
        gt = entry["regular_gt"] + entry["large_gt"]
        return (gt - entry["regular_miss"] - entry["large_miss"]) / gt

    def values_from_json(tag, split, key):
        data = frozen_tables.get(split, {}).get(tag)
        if key in ("worst", "mean_large_synthetic"):
            keys = [k for _, k, group, _ in ROBUST_CONDITIONS if group == "Synthetic Perturbations"
                    and k not in ("worst", "mean_large_synthetic")]
            entries = [raw_summary(tag, split, item) for item in keys]
            if key == "worst":
                checked = ([min(entry["large"] for entry in entries), min(map(regular_plus, entries))]
                           if all(entries) else None)
                stored = [data["worst_large"][0], data["worst_rplus"][0]] if data else None
            else:
                checked = [mean(entry["large"] for entry in entries)] if all(entries) else None
                stored = [data[key]] if data else None
            gt = None
        else:
            entry = raw_summary(tag, split, key)
            checked = [entry["large"], regular_plus(entry), entry["fp_per_image"]] if entry else None
            frozen = data[key] if data else None
            stored = [frozen["large"], frozen["rplus"], frozen["fp"]] if frozen else None
            gt = entry["large_gt"] if entry else frozen["large_gt"] if frozen else None
        if checked and stored and not all(isclose(a, b, rel_tol=1e-12) for a, b in zip(checked, stored, strict=True)):
            raise ValueError(f"Frozen Stage 4 table disagrees with the model summary for {tag}, {key}")
        return checked or stored, gt

    def add(tag, split, condition, group, label, printed, exact, gt, section, line, *, operating=None):
        fields = ("large_recall", "regular_plus_recall", "fp_per_image")
        values = dict.fromkeys((*fields, *(f"reported_{field}" for field in fields)))
        for index, token in enumerate(printed):
            percent = token.endswith("%")
            decimal = Decimal(token.removesuffix("%"))
            idx = 2 if operating and index == 1 else index
            field = fields[idx]
            value = exact[idx] if exact is not None else float(decimal / (100 if percent else 1))
            scaled = value * (100 if percent else 1)
            unit = float(Decimal(1).scaleb(decimal.as_tuple().exponent))
            if abs(scaled - float(decimal)) > unit / 2 + 1e-10:
                raise ValueError(f"Report value {token} differs from Stage 4 {scaled:.12g} for {tag}, {condition}, {field}")
            values[field] = value
            values[f"reported_{field}"] = token
        rows.append(dict(split=split, category=group, condition=label, condition_key=condition, model=tag,
                         severity=severity if group == "Synthetic Perturbations" else None,
                         confidence=None if operating else 0.25, match_iou=0.50,
                         tau_large=operating["tau_large"] if operating else None,
                         tau_small=operating["tau_small"] if operating else None,
                         **values, large_gt=gt, images=(lowlight_images if condition == "natural_lowlight" else
                                                       official_images if split == "official_val"
                                                       and group != "Natural Conditions" else None),
                         report_section=section, report_line=line,
                         verification="stage4_json_verified" if exact is not None else "report_only"))

    number = r"\d+(?:\.\d+)?%?"
    tag_order = [ROBUST_MODELS[re.match(r"T\w+", header).group()] for header in main[0][1:]]
    for condition_prefix, key, group, label in ROBUST_CONDITIONS:
        cells, = (row for row in main[2:] if row[0].startswith(condition_prefix))
        line, = (n for n, text in enumerate(source.splitlines(), 1)
                 if text.startswith("|") and text.strip().strip("|").split("|")[0].strip().replace("**", "") == cells[0]
                 and len(text.strip().strip("|").split("|")) == len(main[0]))
        for tag, cell in zip(tag_order, cells[1:], strict=True):
            printed = re.findall(number, cell)
            expected = 1 if key == "mean_large_synthetic" else 2 if key == "worst" or group == "Natural Conditions" else 3
            if len(printed) != expected:
                raise ValueError(f"Unexpected Markdown metrics at {report_path}:{line}")
            exact, gt = values_from_json(tag, "official_val", key)
            add(tag, "official_val", key, group, label, printed, exact, gt, "Official validation", line)

    correction_keys = {prefix: (key, group, label) for prefix, key, group, label in ROBUST_CONDITIONS}
    correction_keys["合成遮挡"] = correction_keys["部分遮挡"]
    correction_keys["自然严重遮挡"] = correction_keys["自然遮挡 2"]
    for cells in correction[2:]:
        key, group, label = correction_keys[cells[0]]
        line, = (n for n, text in enumerate(source.splitlines(), 1)
                 if text.startswith("|") and [cell.strip() for cell in text.strip().strip("|").split("|")] == cells)
        for alias, cell in zip(correction[0][1:], cells[1:], strict=True):
            tag = ROBUST_MODELS[alias]
            exact, gt = values_from_json(tag, "official_val", key)
            add(tag, "official_val", key, group, label, [cell], exact, gt, "Independent T9/T10 comparison", line)

    param_line, = ((n, text) for n, text in enumerate(source.splitlines(), 1) if text.startswith("**参数集**"))
    parameters = re.findall(r"(T0_512|T6|T2|T9|T8) (\d+\.\d+%)", param_line[1].split("。两个拆分")[0])
    if len(parameters) != len(tag_order):
        raise ValueError("Missing parameter-split worst-condition entries in the report")
    for alias, token in parameters:
        tag = ROBUST_MODELS[alias]
        exact, _ = values_from_json(tag, "parameters", "worst")
        entry = raw_summary(tag, "parameters", "clean")
        add(tag, "parameters", "worst", "Synthetic Perturbations", "Worst", [token], exact,
            entry["large_gt"] if entry else None, "Parameters split", param_line[0])

    dual_path = STAGE4 / "models/frozen-operating_robustness.json"
    dual = read_json(dual_path) if dual_path.is_file() else None
    dual_line, = ((n, text) for n, text in enumerate(source.splitlines(), 1) if text.startswith("按各自在参数集"))
    dual_values = re.findall(r"(T9|T10) .*?\*\*(\d+\.\d+%)\*\*（`(\w+)`，FP/图 (\d+\.\d+)）", dual_line[1])
    if len(dual_values) != 2:
        raise ValueError("Missing T9/T10 dual-threshold values in the report")
    for alias, recall, condition, fp in dual_values:
        tag = ROBUST_MODELS[alias]
        entry = None
        if dual is not None:
            all_conditions = dual[tag]["official_val"]
            worst = min(value["large"] for key, value in all_conditions.items() if key != "clean")
            entry = all_conditions[condition]
            if entry["large"] != worst:
                raise ValueError(f"Reported dual-threshold condition is not the frozen minimum for {tag}")
        exact = [entry["large"], None, entry["fp_per_image"]] if entry else None
        add(tag, "official_val", condition, "Synthetic Perturbations", "Worst (dual threshold)",
            [recall, fp], exact, None, "Frozen dual-threshold evaluation", dual_line[0], operating=entry or
            {"tau_large": None, "tau_small": None})
    return rows


def execute(args):
    if args.stage in ("all", "e1_k_budget", "e4_failure_cases"):
        run_visdrone(args, sweep=args.stage != "e4_failure_cases", failures=args.stage != "e1_k_budget")
    if args.stage in ("all", "e2_dota_stratified"):
        run_dota(args)
    if args.stage in ("all", "e3_resource_audit"):
        run_audit(args)
    if args.stage in ("all", "e5_robustness"):
        write_csv("robustness_summary_verified", robustness_summary(ROOT / "ROBUSTNESS_REPORT.md"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=(*STAGES, "all"), default="all")
    parser.add_argument("--device", help="Override the frozen CUDA device, for example cuda:0")
    parser.add_argument("--dota-root", type=Path, help="DOTA root containing images/val and labels/val")
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    parser.add_argument("--t0-1280-weights", type=Path, default=STRONG_WEIGHTS)
    parser.add_argument("--audit-eval-missing", action="store_true",
                        help="Replay both refined routes on GPU for missing all-area working-point counts")
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "src")]
    sys.dont_write_bytecode = True
    with TemporaryDirectory(prefix=".runtime-", dir=OUT) as runtime:
        os.environ["YOLO_CONFIG_DIR"] = runtime
        execute(args)


if __name__ == "__main__":
    main()
