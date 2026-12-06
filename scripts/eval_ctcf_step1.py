"""Tune CTCF on cached parameters predictions, then replay frozen settings once."""

import argparse
import csv
from dataclasses import asdict, replace
import json
import math
import statistics

from stage4_common import ROOT, load_split, read_json, sha256
from run_multires_detection import evaluate, quality_summary, read_records
from study_multires import OUT as CACHE

from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf


OUT = ROOT / "runs/step1_ctcf"
FROZEN = OUT / "frozen-ctcf-config.json"
ABLATION = OUT / "ablation-parameters.csv"
OFFICIAL_JSON = OUT / "detection-official_val-ctcf.json"
OFFICIAL_CSV = OUT / "detection-official_val-ctcf.csv"
BRANCHES = ("A1", "A2", "B", "C")
LADDER = ("M0_legacy", "M1_upgrade", "M2_trunc_scale", "M3_ctcf_full")
BANDS = ("all", "tiny", "regular")
REGULAR_MAX_DROP = 0.0015
COVERAGE_FIELDS = ("coverage", "missed_coverage", "covered_targets", "missed_covered", "total_tiny",
                   "original_tiny_missed", "mean_area", "mean_windows", "mean_candidates",
                   "actual_budget_images")


def _paths(split):
    return {name: CACHE / f"raw-{split}-{name}.jsonl.gz" for name in ("base", *BRANCHES)}


def _parameters_gt(cfg):
    # study_multires.get_split can write a new split if the original is missing.
    gt = read_json(CACHE / "parameter-split.json")
    if len(gt["images"]) != cfg["parameter_images"]:
        raise ValueError("Cached parameters annotations have an unexpected image count")
    return gt


def _assert_same(observed, reference, path):
    if isinstance(reference, dict):
        if not isinstance(observed, dict) or observed.keys() != reference.keys():
            raise ValueError(f"Legacy parity mismatch in fields at {path}")
        for key, value in reference.items():
            _assert_same(observed[key], value, f"{path}.{key}")
    elif isinstance(reference, float):
        if not math.isclose(observed, reference, rel_tol=1e-9, abs_tol=1e-12):
            raise ValueError(f"Legacy parity mismatch at {path}: {observed!r} vs {reference!r}")
    elif observed != reference:
        raise ValueError(f"Legacy parity mismatch at {path}")


def _legacy_replay(gt, cfg, split, reference_methods=None):
    expected = read_json(CACHE / f"detection-{split}.json")
    if expected["images"] != len(gt["images"]):
        raise ValueError(f"Legacy image count mismatch on {split}")
    actual = quality_summary(gt, _paths(split), cfg)
    keys = list(actual) if reference_methods is None else list(reference_methods)
    if reference_methods is None and actual.keys() != expected["methods"].keys():
        raise ValueError(f"Legacy method set mismatch on {split}")
    for key in keys:
        _assert_same(actual[key], expected["methods"][key], f"{split}.{key}")
    print(f"Legacy parity passed on {split}: {', '.join(keys)}", flush=True)
    return actual, keys


def _read_base(gt, split):
    shapes = {im["id"]: (im["height"], im["width"]) for im in gt["images"]}
    base = list(read_records(_paths(split)["base"]))
    predictions = {r["image_id"]: r["predictions"] for r in base}
    if len(base) != len(shapes) or predictions.keys() != shapes.keys():
        raise ValueError(f"Base cache image IDs do not match {split} annotations")
    return shapes, predictions


def _read_branch(split, branch, shapes):
    raw = list(read_records(_paths(split)[branch]))
    if len(raw) != len(shapes) or {r["image_id"] for r in raw} != shapes.keys():
        raise ValueError(f"{branch} cache image IDs do not match {split} annotations")
    return raw


def _fused_row(gt, cfg, raw, shapes, base, base_matches, legacy, budget, fusion):
    predictions = {}
    for row in raw:
        image = row["image_id"]
        predictions[image] = fuse_ctcf(base[image], row["local"], row["windows"], shapes[image],
                                        budget=budget, config=fusion)
    result = evaluate(gt, predictions, cfg)
    matches = set(result["tiny_ids"])
    result.update({key: legacy[key] for key in COVERAGE_FIELDS})
    result.update(recovered=len(matches - base_matches), lost=len(base_matches - matches))
    return result


def _metrics(row, image_count, baseline):
    metrics = {f"{band}_{key}": value for band in BANDS for key, value in row[band].items()}
    for band in BANDS:
        metrics[f"{band}_fp_per_image"] = row[band]["false_positives"] / image_count
    metrics["regular_delta_pp"] = 100 * (row["regular"]["ap50_95"] - baseline["regular"]["ap50_95"])
    metrics["tiny_delta_pp"] = 100 * (row["tiny"]["ap50_95"] - baseline["tiny"]["ap50_95"])
    metrics.update({key: row.get(key) for key in ("recovered", "lost", *COVERAGE_FIELDS)})
    return metrics


def _add_rates(row, images):
    for band in BANDS:
        row[band]["fp_per_image"] = row[band]["false_positives"] / images


def _write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def _json_output(path, value, *, lock=False):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    if lock:
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
        return
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def _settings(cfg):
    return FusionConfig(fuse_iou=cfg["fuse_iou"], max_det=cfg["max_det"],
                        protect_base_conf=cfg["match_conf"], match_conf=cfg["match_conf"],
                        match_iou=cfg["match_iou"], reference_size=cfg["low_size"])


def _truncation_grid(upgrade):
    same = replace(upgrade, taper_px=12, ios_threshold=0.6, crop_ios_threshold=0.8,
                   regular_px=24, regular_factor=0.4)
    agnostic = replace(same, ios_class_agnostic=True)
    return (
        ("same_ios_soft24", same),
        ("agnostic_ios_soft24", agnostic),
        ("same_ios_edge32", replace(same, taper_px=20, regular_px=32, regular_edge_only=True)),
        ("agnostic_ios_soft24_ios75", replace(agnostic, ios_threshold=0.75)),
        ("agnostic_ios_hard24", replace(agnostic, regular_factor=0)),
        ("agnostic_ios_hard24_ordered", replace(agnostic, regular_factor=0, protect_match_order=True)),
        ("same_ios_soft24_ordered", replace(same, protect_match_order=True)),
        ("same_ios_hard16_ordered", replace(same, taper_px=8, regular_px=16, regular_factor=0,
                                           protect_match_order=True)),
        ("agnostic_ios_hard16_ordered", replace(agnostic, taper_px=8, regular_px=16, regular_factor=0,
                                               protect_match_order=True)),
    )


def _calibration_grid(truncation, budgets):
    profiles = (
        ("identity", (0.25, 0.25, 0.25), 1.0),
        ("boost", (0.18, 0.18, 0.18), 1.0),
        ("damp", (0.32, 0.32, 0.32), 1.0),
        ("budget_mild", (0.22, 0.25, 0.30), 1.0),
        ("budget_strong", (0.25, 0.30, 0.36), 1.0),
        ("budget_mild_sharp", (0.22, 0.25, 0.30), 0.75),
        ("budget_mild_flat", (0.22, 0.25, 0.30), 1.35),
        ("budget_strong_sharp", (0.25, 0.30, 0.36), 0.75),
        ("budget_strong_flat", (0.25, 0.30, 0.36), 1.35),
    )
    for label, thresholds, temperature in profiles:
        yield label, replace(truncation, tau_by_budget=dict(zip(budgets, thresholds)), temperature=temperature)


def _trial_summary(rows, baseline):
    deltas = [r["regular"]["ap50_95"] - baseline["regular"]["ap50_95"] for r in rows.values()]
    lost = sum(r["lost"] for r in rows.values())
    return dict(mean_tiny_ap50_95=statistics.fmean(r["tiny"]["ap50_95"] for r in rows.values()),
                mean_regular_delta_pp=100 * statistics.fmean(deltas),
                worst_regular_delta_pp=100 * min(deltas), lost=lost,
                eligible=lost == 0 and min(deltas) >= -REGULAR_MAX_DROP - 1e-12)


def _best(candidates):
    def key(candidate):
        score = candidate["summary"]
        if score["eligible"]:
            return True, score["mean_tiny_ap50_95"], score["worst_regular_delta_pp"]
        regular_shortfall = max(0, -100 * REGULAR_MAX_DROP - score["worst_regular_delta_pp"])
        return False, -score["lost"], -regular_shortfall, score["mean_tiny_ap50_95"]

    return max(candidates, key=key)


def tune(cfg, gt, legacy, parity_keys):
    if FROZEN.exists():
        raise FileExistsError(f"Frozen configuration already exists at {FROZEN}")
    budgets = cfg["crop_budgets"]
    if tuple(budgets) != (2, 4, 8) or cfg["match_conf"] != 0.25:
        raise ValueError("The Step 1 grid requires budgets 2, 4, 8 and a 0.25 working point")
    shapes, base = _read_base(gt, "parameters")
    raw = _read_branch("parameters", "C", shapes)
    baseline = legacy["base-0"]
    base_matches = set(baseline["tiny_ids"])
    table = [dict(stage="baseline", candidate="base-0", method="base-0", budget=0,
                  **_metrics(baseline, len(shapes), baseline))]

    def record(stage, label, settings, rows):
        summary = _trial_summary(rows, baseline)
        trial = dict(stage=stage, candidate=label, config=settings, summary=summary)
        for budget, row in rows.items():
            table.append(dict(stage=stage, candidate=label, method=f"C-{budget}", budget=budget,
                              config=json.dumps(asdict(settings), sort_keys=True) if settings else "",
                              eligible=summary["eligible"], mean_tiny_ap50_95=summary["mean_tiny_ap50_95"],
                              worst_regular_delta_pp=summary["worst_regular_delta_pp"],
                              **_metrics(row, len(shapes), baseline)))
        _write_csv(ABLATION, table)
        print(f"{stage} {label}: {summary}", flush=True)
        return trial

    def run(stage, label, settings):
        rows = {}
        for budget in budgets:
            rows[budget] = _fused_row(gt, cfg, raw, shapes, base, base_matches, legacy[f"C-{budget}"],
                                      budget, settings)
        return record(stage, label, settings, rows)

    record(LADDER[0], "legacy", None, {b: legacy[f"C-{b}"] for b in budgets})
    m1 = _best([run(LADDER[1], f"eta_{eta:g}", replace(_settings(cfg), eta=eta))
                for eta in (0.0, 0.25, 0.5, 1.0)])
    truncation = [run(LADDER[2], label, settings) for label, settings in _truncation_grid(m1["config"])]
    m2 = _best(truncation)
    calibrated = [run(LADDER[3], label, settings)
                  for label, settings in _calibration_grid(m2["config"], budgets)]
    if not any(trial["summary"]["eligible"] for trial in calibrated):
        # Keep the regular-band safeguard in the search even if it did not win M2.
        conservative = next(row for row in truncation if row["candidate"] == "same_ios_hard16_ordered")
        if conservative is not m2:
            calibrated.extend(run(LADDER[3], f"hard16_{label}", settings)
                              for label, settings in _calibration_grid(conservative["config"], budgets))
    m3 = _best(calibrated)
    calibrated.extend(run(LADDER[3], f"{m3['candidate']}_eta_{eta:g}", replace(m3["config"], eta=eta))
                      for eta in (0.0, 0.25, 0.5, 1.0) if eta != m3["config"].eta)
    m3 = _best(calibrated)
    selected = {row["stage"]: row for row in (m1, m2, m3)}
    for row in table:
        row["selected_for_ladder"] = (
            row["stage"] == LADDER[0]
            or (row["stage"] in selected and row["candidate"] == selected[row["stage"]]["candidate"])
        )
    _write_csv(ABLATION, table)
    if not m3["summary"]["eligible"]:
        raise RuntimeError("No M3 configuration passed the parameters constraints. See the ablation CSV.")

    _json_output(FROZEN, dict(schema_version=1, selection_split="parameters", selection_images=len(shapes),
                             selection_methods=[f"C-{b}" for b in budgets],
                             objective="mean tiny AP50:95 across C-2, C-4 and C-8",
                             maximum_regular_drop_pp=100 * REGULAR_MAX_DROP, maximum_tiny_lost=0,
                             regular_constraint_scope="each selected budget",
                             parameter_legacy_parity=parity_keys, evaluation_config=cfg,
                             selected={stage: dict(candidate=row["candidate"], config=asdict(row["config"]),
                                                   parameters_summary=row["summary"])
                                       for stage, row in selected.items()}), lock=True)
    print(f"Frozen configuration written to {FROZEN}", flush=True)


def official_val():
    if not FROZEN.is_file():
        raise FileNotFoundError(f"Freeze the parameters configuration first: {FROZEN}")
    lock = read_json(FROZEN)
    cfg = lock["evaluation_config"]
    if (lock["schema_version"] != 1 or lock["selection_split"] != "parameters"
            or lock["selection_images"] != cfg["parameter_images"]
            or not lock["selected"][LADDER[3]]["parameters_summary"]["eligible"]):
        raise ValueError("Invalid parameters freeze")
    frozen_sha = sha256(FROZEN)
    if OFFICIAL_JSON.exists():
        finished = read_json(OFFICIAL_JSON)
        if finished["frozen_config_sha256"] != frozen_sha:
            raise ValueError("Saved official results were produced under a different frozen config")
        if not OFFICIAL_CSV.exists():
            _write_official_csv(finished)
        print(f"Official replay already recorded in {OFFICIAL_JSON}", flush=True)
        return
    marker = OUT / "official-val-replay.lock"
    with marker.open("x", encoding="utf-8"):
        pass
    try:
        if not OFFICIAL_JSON.exists():
            _official_replay(lock, frozen_sha)
    finally:
        marker.unlink()


def _official_replay(lock, frozen_sha):
    cfg = lock["evaluation_config"]
    configs = {}
    for stage in LADDER[1:]:
        values = dict(lock["selected"][stage]["config"])
        if values["tau_by_budget"] is not None:
            values["tau_by_budget"] = {int(k): v for k, v in values["tau_by_budget"].items()}
        configs[stage] = FusionConfig(**values)
    gt = load_split("official_val")
    if len(gt["images"]) != 548:
        raise ValueError("Expected 548 official validation images")
    legacy, parity_keys = _legacy_replay(gt, cfg, "official_val", ("base-0", "C-8"))
    shapes, base = _read_base(gt, "official_val")
    baseline = legacy.pop("base-0")
    baseline.update(recovered=0, lost=0)
    matches = set(baseline["tiny_ids"])
    methods = {stage: {} for stage in LADDER}
    methods[LADDER[0]] = legacy
    for branch in BRANCHES:
        raw = _read_branch("official_val", branch, shapes)
        for budget in cfg["crop_budgets"]:
            name = f"{branch}-{budget}"
            for stage, fusion in configs.items():
                row = _fused_row(gt, cfg, raw, shapes, base, matches, legacy[name], budget, fusion)
                methods[stage][name] = row
                print(stage, name, row["tiny"]["ap50_95"], row["regular"]["ap50_95"],
                      row["recovered"], row["lost"], flush=True)
        del raw
    _add_rates(baseline, len(shapes))
    for rows in methods.values():
        for row in rows.values():
            _add_rates(row, len(shapes))
    if sha256(FROZEN) != frozen_sha:
        raise ValueError("Frozen configuration changed during replay")
    result = dict(split="official_val", images=len(shapes), frozen_config_sha256=frozen_sha,
                  legacy_parity=parity_keys, frozen_config=lock, baseline={"base-0": baseline}, methods=methods)
    _json_output(OFFICIAL_JSON, result)
    _write_official_csv(result)


def _write_official_csv(result):
    baseline = result["baseline"]["base-0"]
    images = result["images"]
    rows = [dict(stage="baseline", method="base-0", branch="base", budget=0,
                 **_metrics(baseline, images, baseline))]
    for stage, methods in result["methods"].items():
        for method, row in methods.items():
            branch, budget = method.split("-")
            rows.append(dict(stage=stage, method=method, branch=branch, budget=int(budget),
                             **_metrics(row, images, baseline)))
    _write_csv(OFFICIAL_CSV, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("parity", "parameters", "official_val", "all"), default="all",
                        help="Parity alone checks parameters. Official parity runs inside the frozen replay.")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("parity", "parameters") or (args.stage == "all" and not FROZEN.exists()):
        cfg = read_json(ROOT / "configs/multi_resolution.json")
        gt = _parameters_gt(cfg)
        legacy, keys = _legacy_replay(gt, cfg, "parameters")
        if args.stage != "parity":
            tune(cfg, gt, legacy, keys)
    if args.stage in ("official_val", "all"):
        official_val()


if __name__ == "__main__":
    main()
