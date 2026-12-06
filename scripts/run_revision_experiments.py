"""Run the frozen Route B revision studies and paired scene bootstrap."""

from __future__ import annotations

import argparse
import os
import random
from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, fields, replace
from io import StringIO
from itertools import product
from pathlib import Path

import numpy as np

from benchmark_controlled_fusion_and_testdev import (
    DEFAULT_T0_1280, G1, G2, G4, REF, TESTDEV_GT, ControlledPipeline, FusionGroup, TimingTrace,
    _baseline_provenance, _decode, _full_point, _group_predictions, _independent_testdev,
    _timing_report, iso_fp_tiny_recall, load_official_gt,
)
from run_route_b_final_benchmark import (
    DATA, ROOT, BASELINES, RANGES, ROUTES, FrameCache, FinalQuality, MAX_REGULAR_DROP,
    TIMING_IMAGES, TIMING_REPEATS, TIMING_SEED, _check_freeze_unchanged, _environment,
    _fusion_config, _load_gt, _validate_freeze, _write_json, _write_table, selection_cohort,
)
from stage4_common import gflops, read_json, sha256

from map_yolo.scale_metrics import COCO_IOUS, _ap_stats, _evaluate
from map_yolo.scene_bootstrap import APMatches, IsoFPMatches, paired_interval, scene_draws
from map_yolo.visdrone import scene_id


OUT = ROOT / "runs/route_b/revision"
FROZEN_REFINE = OUT / "frozen-ctcf-refine.json"
CIOU_WEIGHTS = ROOT / "runs/route_b/sniper_training/T0_640_sniper_416_noNWD/weights/last.pt"
STAGES = ("ctcf_refine", "selection_zoom_2x2", "sniper_nwd_ablation", "bootstrap_ci", "all")
SCOUT = replace(BASELINES[0], name="Scout")
SPLITS = {"official_val": (548, 76), "test-dev": (1610, 61)}
REPLAY_GROUPS = (FusionGroup("RB7", ROUTES[6], ("CTCF", "CTCF_Refine")),
                 FusionGroup("RB8", ROUTES[7], ("CTCF", "CTCF_Refine")))
VARIANTS = ("CTCF", "NMS", "SCAHI_f13")
REFINE_GRID = tuple(product((0.55, 0.65, 0.75), (-0.05, 0.0, 0.05)))
AP, ISOFP = "tiny_ap50_95", "iso_fp_tiny_recall"
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 2000, 42
COMPARISONS = {
    "official_val": (
        ("G2_SCAHI_f13", REF.name, AP, None),
        ("G2_NMS", REF.name, ISOFP, 7.98),
        ("G2_SCAHI_f13", "G1_SCAHI_f13", AP, None),
        ("G2_SCAHI_f13", "G4_SCAHI_f13", AP, None),
        ("RB8_CTCF_Refine", "RB8_CTCF", AP, None),
    ),
    "test-dev": (
        ("G2_SCAHI_f13", REF.name, AP, None),
        ("G2_SCAHI_f13", BASELINES[2].name, AP, None),
        ("G2_SCAHI_f13", "G4_SCAHI_f13", AP, None),
        ("G2_NMS", "G4_NMS", ISOFP, 5.43),
        ("RB8_CTCF_Refine", "RB8_CTCF", AP, None),
    ),
}


@contextmanager
def _revision_lock():
    marker = OUT / "benchmark.lock"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        marker.unlink()


def _receipt(path, protocol):
    if path.is_file():
        report = read_json(path)
        if report["protocol"] != protocol:
            raise ValueError(f"Recorded protocol differs from current inputs: {path}")
        return report
    return None


def _publish(path, report):
    _write_json(path, report)
    _write_table(path.with_suffix(".csv"), report["rows"])


def _cached_report(path, protocol):
    report = _receipt(path, protocol)
    if report is not None and not path.with_suffix(".csv").is_file():
        _write_table(path.with_suffix(".csv"), report["rows"])
    return report


def _write_matches(path, matches):
    arrays = {f"{metric}/{method}/{field.name}": getattr(value, field.name)
              for (metric, method), value in matches.items() for field in fields(value)}
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return sha256(path)


def _read_matches(path, checksum, required):
    if not path.is_file() or sha256(path) != checksum:
        raise ValueError(f"Missing or modified match cache: {path}")
    with np.load(path, allow_pickle=False) as arrays:
        result = {}
        for metric, method in required:
            cls = APMatches if metric == AP else IsoFPMatches
            result[metric, method] = cls(**{
                field.name: arrays[f"{metric}/{method}/{field.name}"] for field in fields(cls)
            })
    return result


def _ctcf_cache(split):
    return OUT / f"ctcf_refine_{split}_matches.npz"


def _sniper_manifest(settings):
    weights = ROOT / settings["weights"]["SniperNWD"]
    manifest_path = weights.parent.parent / "training_manifest.json"
    manifest = read_json(manifest_path)
    if (manifest["ultralytics_args"]["seed"] != 42
            or manifest["checkpoint_sha256"] != settings["weights_sha256"]["SniperNWD"]):
        raise ValueError("Revision replay requires the frozen seed-42 SniperNWD checkpoint")
    return manifest_path, manifest


def _ciou_provenance(settings, nwd):
    path = CIOU_WEIGHTS.parent.parent / "training_manifest.json"
    ciou = read_json(path)
    expected = dict(nwd["recall"], nwd_weight=0.0)
    hashes = ("init_sha256", "dataset_yaml_sha256", "prepare_manifest_sha256")
    # Worker count and device affect execution. All recorded training and loss
    # settings that define the comparison must agree apart from NWD weight.
    def training(manifest):
        return {key: value for key, value in manifest["ultralytics_args"].items()
                if key not in {"device", "workers"}}

    weight_hash = sha256(CIOU_WEIGHTS)
    if (ciou["schema_version"] != nwd["schema_version"] or ciou["checkpoint_sha256"] != weight_hash
            or ciou["init_sha256"] != settings["weights_sha256"]["T0_640"]
            or nwd["recall"]["nwd_weight"] <= 0 or ciou["recall"] != expected
            or training(ciou) != training(nwd) or any(ciou[key] != nwd[key] for key in hashes)):
        raise ValueError("Sniper_CIoU and Sniper_NWD must share initializer, crops and training settings")
    return dict(checkpoint_sha256=weight_hash, manifest_sha256=sha256(path),
                nwd_weight=ciou["recall"]["nwd_weight"], nwd_comparator_weight=nwd["recall"]["nwd_weight"])


class Revision:
    def __init__(self, args):
        self.lock, self.digest, self.configs, self.cohort = _validate_freeze()
        frozen = self.lock["settings"]
        self.sniper_path, self.sniper = _sniper_manifest(frozen)
        self.sniper_sha = sha256(self.sniper_path)
        self.strong = (ROOT / args.t0_1280_weights).resolve(strict=True)
        self.provenance = _baseline_provenance(self.strong, frozen)
        self.settings = dict(frozen, half=False, weights=dict(frozen["weights"], T0_1280=str(self.strong)))
        self.args = args

    def split(self, name):
        if name == "official_val":
            path = DATA / "official_val.json"
            gt = load_official_gt(self.cohort)
            image_root = self.args.official_image_root
        else:
            path = TESTDEV_GT
            gt = _load_gt(path, SPLITS[name][0])
            _independent_testdev(gt, self.cohort)
            image_root = self.args.testdev_image_root
        if image_root is not None:
            gt["image_root"] = str(image_root.resolve(strict=True))
        images, scenes = SPLITS[name]
        source = dict(split=name, images=images, scenes=scenes, image_root=str(gt["image_root"]),
                      annotations_sha256=sha256(path))
        return gt, path, source

    def protocol(self, **details):
        return dict(schema_version=1, route_b_freeze_sha256=self.digest, sniper_manifest_sha256=self.sniper_sha,
                    t0_1280=self.provenance, **details)

    def verify(self, path=None, digest=None):
        _check_freeze_unchanged(self.lock, self.digest)
        if (sha256(self.sniper_path) != self.sniper_sha
                or _baseline_provenance(self.strong, self.lock["settings"]) != self.provenance
                or (path is not None and sha256(path) != digest)):
            raise ValueError("Benchmark inputs changed during the revision run")


def _predict(gt, settings, baselines, groups, configs, *, refinements=None, coverage=False):
    pipeline = ControlledPipeline(settings)
    scorer = FinalQuality(gt, settings, pipeline.fusion)
    predictions, windows, flops = defaultdict(dict), defaultdict(dict), defaultdict(float)

    def forward_flops(call):
        _, model, size, shape = call
        if (model, shape) not in pipeline.flops:
            pipeline.flops[model, shape] = gflops(pipeline.detector(model, size), shape)
        return pipeline.flops[model, shape]

    for index, image in enumerate(gt["images"], 1):
        identity = image["id"]
        pixels = _decode(gt, image)
        route_windows = {} if coverage else None
        trace = TimingTrace([], None) if coverage else None
        outputs, _ = pipeline.predict_frame(pixels, baselines, groups, configs, trace=trace,
                                            refine_configs=refinements, route_windows=route_windows)
        if SCOUT.name in outputs:
            outputs[SCOUT.name] = outputs[SCOUT.name][:settings["base_cap"]]
        excluded = scorer.excluded_boxes(identity, FrameCache(pixels.shape[:2], outputs, {}, {}, {}))
        for name, rows in outputs.items():
            values = [(*row["xyxy"], row["confidence"], row["class_id"])
                      for row in rows if tuple(row["xyxy"]) not in excluded]
            predictions[name][identity] = np.asarray(values, dtype=np.float64).reshape(-1, 6)
        if coverage:
            # The 2x2 uses one forward per packed route. The shared Scout
            # contributes once to the independent cost of every matrix cell.
            scout_call = next(call for call in trace.calls if call[1:3] == (SCOUT.scout, SCOUT.size))
            pack_calls = iter(call for call in trace.calls if call[0] == "sniper")
            for group in groups:
                name = group.route.name
                windows[name][identity] = route_windows[name]
                flops[name] += forward_flops(scout_call)
                if route_windows[name]:
                    flops[name] += forward_flops(next(pack_calls))
        if index % 50 == 0 or index == len(gt["images"]):
            print(f"Shared revision inference for {index}/{len(gt['images'])} images", flush=True)

    environment = _environment(pipeline)
    torch = pipeline.torch
    del pipeline
    torch.cuda.empty_cache()
    return scorer, predictions, windows, {k: v / len(gt["images"]) for k, v in flops.items()}, environment


def _quality(scorer, grouped, scout_hits, ref, *, cache_tiny=False):
    point = scorer._point(grouped, RANGES)
    hits = scorer.tiny_hits(point=point)
    bands = scorer._point_by_band(point)
    full = _full_point(scorer, grouped)
    iso = iso_fp_tiny_recall(full, ref_tiny_fp=ref["tiny"], ref_all_fp=ref["all"],
                             tiny_budgets=(), all_budgets=())
    with redirect_stdout(StringIO()):
        ap = _evaluate(scorer.truth, grouped, scorer.scales, RANGES[:2], COCO_IOUS,
                       scorer.fusion.max_det, ap=True)
    row = dict(all_ap50_95=_ap_stats(ap, 0)["ap50_95"], tiny_ap50_95=_ap_stats(ap, 1)["ap50_95"],
               tiny_ap50=_ap_stats(ap, 1)["ap50"], tiny_recall=bands["tiny"]["recall"],
               iso_fp_tiny_recall_ref=iso["tiny_recall_at_tiny_fp_ref"],
               recovered=len(hits - scout_hits), lost=len(scout_hits - hits))
    return row, APMatches.from_eval(ap, RANGES[1]) if cache_tiny else None


def _quality_rows(gt, settings, groups, configs, *, refinements=None, coverage=False, cache_rb8=False):
    scorer, predictions, windows, flops, environment = _predict(
        gt, settings, (SCOUT, REF), groups, configs, refinements=refinements, coverage=coverage)
    scout_hits = scorer.tiny_hits(_group_predictions(predictions.pop(SCOUT.name), scorer))
    ref_point = scorer._point(_group_predictions(predictions.pop(REF.name), scorer), RANGES)
    ref = {band: row["fp_per_image"] for band, row in scorer._point_by_band(ref_point).items()
           if band in ("tiny", "all")}
    rows, matches = [], {}
    for group in groups:
        route = group.route
        extra = {}
        if coverage:
            covered = scorer.coverage(windows[route.name], scout_hits, settings["coverage_fraction"])
            extra = dict(coverage=covered["rate"], covered=covered["covered"],
                         scout_missed=covered["scout_missed"], mean_windows=covered["mean_windows"],
                         gflops=flops[route.name])
        for variant in group.variants:
            name = group.name(variant)
            quality, match = _quality(scorer, _group_predictions(predictions.pop(name), scorer), scout_hits, ref,
                                      cache_tiny=cache_rb8 and group.prefix == "RB8")
            if match is not None:
                matches[AP, name] = match
            rows.append(dict(method=name, route=route.name, selector=route.selector, mode=route.mode,
                             sniper=route.sniper, fusion=variant, **quality, **extra))
    return dict(rows=rows, reference_budget=ref, environment=environment), matches


def _refine_configs(configs, groups, choices):
    return {group.name(variant): replace(configs[group.route.name], refine_iou=iou, refine_conf_margin=margin)
            for group in groups for variant, iou, margin in choices}


def _select_refinement(trials):
    return min((row for row in trials if row["eligible"]),
               key=lambda row: (-row["mean_tiny_ap50_95"], row["refine_iou"], row["refine_conf_margin"]),
               default=None)


def _select_tradeoff_refinement(trials):
    """Fallback when no coordinate-mutating setting preserves lost==0 on clean_100."""
    return min((row for row in trials
                if all(route["regular_ap_drop"] <= MAX_REGULAR_DROP for route in row["routes"].values())),
               key=lambda row: (-row["mean_tiny_ap50_95"], row["refine_iou"], row["refine_conf_margin"]),
               default=None)


def _freeze_refinement(revision):
    protocol = revision.protocol(split="clean_100", images=100, scenes=26,
                                 development_sha256=revision.cohort["development_sha256"],
                                 parameters_sha256=revision.cohort["parameters_sha256"],
                                 refine_grid=[list(pair) for pair in REFINE_GRID],
                                 routes=[group.route.name for group in REPLAY_GROUPS],
                                 objective="Mean Tiny AP50:95 across RB7 and RB8",
                                 regular_reference="Corresponding unrefined CTCF on clean_100",
                                 max_regular_drop=MAX_REGULAR_DROP, max_lost_per_route=0,
                                 fallback_when_no_zero_loss="maximize mean_tiny_ap50_95 subject to regular_ap_drop <= max_regular_drop")
    recorded = _receipt(FROZEN_REFINE, protocol)
    if recorded is not None:
        expected = _select_refinement(recorded["trials"]) or _select_tradeoff_refinement(recorded["trials"])
        if recorded["winner"] != expected or recorded["winner"] is None:
            raise ValueError("The frozen refinement does not match the clean_100 winner")
        return recorded

    clean, audit = selection_cohort(revision.lock["settings"])
    if audit != revision.cohort:
        raise ValueError("Current clean_100 provenance differs from frozen Route B")
    choices = [(f"CTCF_Refine_{i}", iou, margin) for i, (iou, margin) in enumerate(REFINE_GRID)]
    groups = [replace(group, variants=("CTCF", *(variant for variant, _, _ in choices)))
              for group in REPLAY_GROUPS]
    refine = _refine_configs(revision.configs, groups, choices)
    scorer, predictions, *_ = _predict(clean, revision.settings, (SCOUT,), groups,
                                       revision.configs, refinements=refine)
    hits = scorer.tiny_hits(_group_predictions(predictions.pop(SCOUT.name), scorer))
    regular_ap = {}
    for group in groups:
        base = _group_predictions(predictions.pop(group.name("CTCF")), scorer)
        regular_ap[group.prefix] = scorer.calibration_score(base, hits, 0.0)["regular_ap50_95"]
    trials = []
    for variant, iou, margin in choices:
        routes = {}
        for group in groups:
            reference = regular_ap[group.prefix]
            grouped = _group_predictions(predictions.pop(group.name(variant)), scorer)
            result = scorer.calibration_score(grouped, hits, reference - MAX_REGULAR_DROP)
            routes[group.prefix] = dict(result, regular_ap_drop=reference - result["regular_ap50_95"])
        trials.append(dict(refine_iou=iou, refine_conf_margin=margin, routes=routes,
                           mean_tiny_ap50_95=float(np.mean([row["tiny_ap50_95"] for row in routes.values()])),
                           eligible=all(row["eligible"] for row in routes.values())))
    revision.verify()
    if any(sha256(DATA / f"{part}.json") != audit[f"{part}_sha256"]
           for part in ("development", "parameters")):
        raise ValueError("Calibration annotations changed during inference")
    strict_winner = _select_refinement(trials)
    winner = strict_winner if strict_winner is not None else _select_tradeoff_refinement(trials)
    report = dict(protocol=protocol, regular_ctcf_ap50_95=regular_ap, trials=trials,
                  strict_zero_loss_feasible=strict_winner is not None,
                  selection_mode=("strict_zero_loss" if strict_winner is not None
                                  else "relaxed_tradeoff_no_zero_loss_candidate"),
                  winner=winner)
    if winner is None:
        _write_json(OUT / "ctcf_refine_calibration_ineligible.json", report)
        raise ValueError("No clean_100 refinement satisfies regular-AP limits")
    _write_json(FROZEN_REFINE, report)
    return report


def ctcf_refine(revision):
    winner = _freeze_refinement(revision)["winner"]
    frozen_sha = sha256(FROZEN_REFINE)
    choices = (("CTCF_Refine", winner["refine_iou"], winner["refine_conf_margin"]),)
    refine = _refine_configs(revision.configs, REPLAY_GROUPS, choices)
    splits = {}
    test_dev = revision.split("test-dev")
    for split in ("official_val", "test-dev"):
        gt, path, source = test_dev if split == "test-dev" else revision.split(split)
        protocol = revision.protocol(source=source, refinement_sha256=frozen_sha)
        receipt = OUT / f"ctcf_refine_{split}.json"
        report = _receipt(receipt, protocol)
        if report is None:
            report, matches = _quality_rows(gt, revision.settings, REPLAY_GROUPS, revision.configs,
                                           refinements=refine, cache_rb8=True)
            revision.verify(path, source["annotations_sha256"])
            if sha256(FROZEN_REFINE) != frozen_sha:
                raise ValueError("Refinement freeze changed during holdout inference")
            report.update(protocol=protocol, matches_sha256=_write_matches(_ctcf_cache(split), matches))
            _write_json(receipt, report)
        splits[split] = report

    gt, path, source = test_dev
    sampled = random.Random(TIMING_SEED).sample(sorted(gt["images"], key=lambda row: row["file_name"]), TIMING_IMAGES)
    timing_protocol = revision.protocol(source=source, refinement_sha256=frozen_sha, seed=TIMING_SEED,
                                        repeats=TIMING_REPEATS, sampled_images=[row["file_name"] for row in sampled])
    timing_path = OUT / "ctcf_refine_timing.json"
    timing = _receipt(timing_path, timing_protocol)
    if timing is None:
        timing = _timing_report(gt, revision.settings, revision.configs, sampled, baselines=(),
                                groups=(REPLAY_GROUPS[1],), refine_configs=refine)
        revision.verify(path, source["annotations_sha256"])
        if sha256(FROZEN_REFINE) != frozen_sha:
            raise ValueError("Refinement freeze changed during timing")
        timing.update(protocol=timing_protocol)
        _write_json(timing_path, timing)

    times = {row["method"]: {key: row[key] for key in ("median_ms", "p90_ms", "samples")}
             for row in timing["rows"]}
    rows = [dict(split=split, **row, **(times.get(row["method"], {}) if split == "test-dev" else {}))
            for split, data in splits.items() for row in data["rows"]]
    _publish(OUT / "ctcf_refine_summary.json", dict(winner=winner, splits=splits, timing=timing, rows=rows))


def selection_zoom_2x2(revision):
    groups, configs = [], dict(revision.configs)
    for label, selector in (("SAHI_grid4", "sahi_grid4"), ("P3_cluster", "p3_cluster")):
        for resolution, template in (("pack672_native", ROUTES[6]), ("pack960_zoom", ROUTES[7])):
            name = f"{label}_{resolution}"
            groups.append(FusionGroup(name, replace(template, name=name, selector=selector), VARIANTS))
            configs[name] = revision.configs[template.name]
    gt, path, source = revision.split("official_val")
    protocol = revision.protocol(source=source, groups=[asdict(group.route) for group in groups],
                                 fusions=list(VARIANTS), coverage_fraction=revision.settings["coverage_fraction"],
                                 zoom_factors={"packed_672_native": 1.0, "packed_960_zoom": 1.45})
    output = OUT / "selection_zoom_2x2.json"
    if _cached_report(output, protocol) is None:
        report, _ = _quality_rows(gt, revision.settings, groups, configs, coverage=True)
        for row in report["rows"]:
            row["zoom"] = protocol["zoom_factors"][row["mode"]]
        revision.verify(path, source["annotations_sha256"])
        _publish(output, dict(protocol=protocol, **report))


def sniper_nwd_ablation(revision):
    provenance = _ciou_provenance(revision.settings, revision.sniper)
    settings = dict(revision.settings, weights=dict(revision.settings["weights"], Sniper_CIoU=str(CIOU_WEIGHTS)))
    groups, configs = [], dict(revision.configs)
    for name, model in (("T0_640", "T0_640"), ("Sniper_CIoU", "Sniper_CIoU"), ("Sniper_NWD", "SniperNWD")):
        groups.append(FusionGroup(name, replace(ROUTES[7], name=name, sniper=model), VARIANTS))
        configs[name] = revision.configs[ROUTES[7].name]
    gt, path, source = revision.split("official_val")
    protocol = revision.protocol(source=source, ciou=provenance,
                                 groups=[asdict(group.route) for group in groups], fusions=list(VARIANTS),
                                 fixed_ctcf_route=ROUTES[7].name)
    output = OUT / "sniper_nwd_ablation.json"
    if _cached_report(output, protocol) is None:
        report, _ = _quality_rows(gt, settings, groups, configs)
        by_method = {row["method"]: row for row in report["rows"]}
        contrasts = []
        for fusion in VARIANTS:
            for left, right, name in (("Sniper_CIoU", "T0_640", "crop_data_and_ignore"),
                                      ("Sniper_NWD", "Sniper_CIoU", "pixel_space_nwd")):
                keys = ("all_ap50_95", "tiny_ap50_95", "tiny_ap50", "tiny_recall", "iso_fp_tiny_recall_ref")
                a, b = by_method[f"{left}_{fusion}"], by_method[f"{right}_{fusion}"]
                contrasts.append(dict(fusion=fusion, contrast=name, left=a["method"], right=b["method"],
                                      **{f"delta_{key}": a[key] - b[key] for key in keys}))
        revision.verify(path, source["annotations_sha256"])
        if _ciou_provenance(revision.settings, revision.sniper) != provenance:
            raise ValueError("Sniper_CIoU provenance changed during inference")
        _publish(output, dict(protocol=protocol, contrasts=contrasts, **report))


def _historical_matches(revision, split, gt, path, source, required):
    cache = OUT / f"bootstrap_{split}_historical_matches.npz"
    metadata = cache.with_suffix(".json")
    protocol = revision.protocol(source=source, match_keys=[list(key) for key in sorted(required)],
                                 matcher="pycocotools")
    report = _receipt(metadata, protocol)
    if report is not None:
        return _read_matches(cache, report["matches_sha256"], required), report["matches_sha256"]

    names = {name for _, name in required}
    groups = []
    for prefix, group in (("G1", G1), ("G2", G2), ("G4", G4)):
        variants = tuple(v for v in group.variants if f"{prefix}_{v}" in names)
        if variants:
            groups.append(replace(group, prefix=prefix, variants=variants))
    baselines = tuple(row for row in (REF, BASELINES[2]) if row.name in names)
    scorer, predictions, *_ = _predict(gt, revision.settings, baselines, groups, revision.configs)
    matches = {}
    for name in sorted(names):
        grouped = _group_predictions(predictions.pop(name), scorer)
        if (AP, name) in required:
            with redirect_stdout(StringIO()):
                evaluated = _evaluate(scorer.truth, grouped, scorer.scales, [RANGES[1]], COCO_IOUS,
                                      scorer.fusion.max_det, ap=False)
            matches[AP, name] = APMatches.from_eval(evaluated, RANGES[1])
        if (ISOFP, name) in required:
            matches[ISOFP, name] = IsoFPMatches.from_eval(_full_point(scorer, grouped), RANGES[1])
    revision.verify(path, source["annotations_sha256"])
    digest = _write_matches(cache, matches)
    _write_json(metadata, dict(protocol=protocol, matches_sha256=digest))
    return matches, digest


def bootstrap_ci(revision):
    if not FROZEN_REFINE.is_file():
        raise FileNotFoundError("Run --stage ctcf_refine to freeze the refinement and record both holdouts")
    output = OUT / "scene_bootstrap_ci.json"
    frozen_sha = sha256(FROZEN_REFINE)
    inputs, match_data = {}, {}
    for split, contrasts in COMPARISONS.items():
        gt, path, source = revision.split(split)
        receipt = OUT / f"ctcf_refine_{split}.json"
        replay = _receipt(receipt, revision.protocol(source=source, refinement_sha256=frozen_sha))
        if replay is None:
            raise FileNotFoundError(f"Record the CTCF-Refine holdout first: {receipt}")
        all_keys = {(metric, name) for left, right, metric, _ in contrasts for name in (left, right)}
        refine_keys = {key for key in all_keys if key[1].startswith("RB8_")}
        matches = _read_matches(_ctcf_cache(split), replay["matches_sha256"], refine_keys)
        historical, digest = _historical_matches(revision, split, gt, path, source, all_keys - refine_keys)
        matches.update(historical)
        by_image = {row["id"]: scene_id(row["file_name"]) for row in gt["images"]}
        scenes = sorted(set(by_image.values()))
        if len(scenes) != source["scenes"]:
            raise ValueError(f"Expected {source['scenes']} scenes on {split}")
        match_data[split] = matches, by_image, scenes
        inputs[split] = dict(source=source, historical_matches_sha256=digest,
                             refined_matches_sha256=replay["matches_sha256"],
                             contrasts=[list(row) for row in contrasts], scene_ids=scenes)

    protocol = revision.protocol(splits=inputs, refinement_sha256=frozen_sha, seed=BOOTSTRAP_SEED,
                                 resamples=BOOTSTRAP_RESAMPLES, ci="95% percentile",
                                 p_value="Twice the smaller inclusive tail probability around zero, capped at 1",
                                 tied_score_order="Stable original image ID order, then duplicate image copy")
    if _cached_report(output, protocol) is not None:
        return
    rows = []
    for split, contrasts in COMPARISONS.items():
        matches, by_image, scenes = match_data[split]
        scene_index = {scene: i for i, scene in enumerate(scenes)}
        draws = scene_draws(len(scenes), resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED)
        values = {}
        for left, right, metric, budget in contrasts:
            for name in (left, right):
                key = metric, name, budget
                if key not in values:
                    match = matches[metric, name]
                    if set(match.image_ids) != set(by_image) or len(match.image_ids) != len(by_image):
                        raise ValueError(f"Match cache has different image IDs for {split}/{name}")
                    image_scenes = [scene_index[by_image[i]] for i in match.image_ids]
                    kwargs = {"budget": budget} if metric == ISOFP else {}
                    values[key] = match.evaluate(image_scenes, draws, **kwargs)
            rows.append(dict(split=split, scenes=len(scenes), resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED,
                             metric=metric, fp_budget=budget, left=left, right=right,
                             **paired_interval(values[metric, left, budget], values[metric, right, budget])))
    _publish(output, dict(protocol=protocol, rows=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--t0-1280-weights", type=Path, default=DEFAULT_T0_1280)
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stages = dict(zip(STAGES, (ctcf_refine, selection_zoom_2x2, sniper_nwd_ablation, bootstrap_ci)))
    with _revision_lock():
        revision = Revision(args)
        for stage in stages.values() if args.stage == "all" else (stages[args.stage],):
            stage(revision)


if __name__ == "__main__":
    main()
