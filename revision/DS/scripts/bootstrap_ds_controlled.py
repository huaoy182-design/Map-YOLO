"""Reproduce the controlled DS paired AP intervals from saved scene matches (CPU)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from compute_ds_paired_stats import _convert_scene_json

DS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DS.parent / "shared" / "scripts"))
from paired_bootstrap import paired_scene_ap_bootstrap

EVAL = DS / "results" / "controlled_eval"
OUT = DS / "results" / "paired_stats"
SPLITS = ("official_val", "test-dev")
CHECKPOINTS = ("last", "best")
COMPARATORS = {
    "dense_992_static": ("Dense 992 static", ""),
    "dense_1024_static": ("Dense 1024 static", ""),
    "dense_1280_static": ("Dense 1280 static", ""),
    "ds_binary": ("DS-Binary M=5", "_M5"),
    "ds_count_bce": ("DS-Count+BCE M=5", "_M5"),
    "ds_nodisjoint": ("DS-NoDisjoint M=5", "_M5"),
}


def scene_path(method: str, checkpoint: str, suffix: str, split: str) -> Path:
    return EVAL / f"scene_matches_{method}_e35_s42_{checkpoint}{suffix}_{split}.json"


def eval_row(method: str, checkpoint: str, suffix: str, split: str) -> dict:
    path = EVAL / f"eval_{method}_e35_s42_{checkpoint}.csv"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return next(
            row for row in csv.DictReader(stream)
            if row["split"] == split and row["budget"] == suffix.removeprefix("_M")
        )


def run_group(task: tuple[str, str]) -> list[dict]:
    checkpoint, split = task
    path_a = scene_path("ds_rank", checkpoint, "_M5", split)
    eval_a = eval_row("ds_rank", checkpoint, "_M5", split)
    data_a = _convert_scene_json(path_a)
    rows = []
    for method, (label, suffix) in COMPARATORS.items():
        path_b = scene_path(method, checkpoint, suffix, split)
        eval_b = eval_row(method, checkpoint, suffix, split)
        data_b = _convert_scene_json(path_b)
        for band in ("all", "tiny"):
            for scene, values in data_a[band].items():
                gt_a = {key: obj["gt"] for key, obj in values.items() if obj["gt"]}
                gt_b = {key: obj["gt"] for key, obj in data_b[band][scene].items() if obj["gt"]}
                if gt_a != gt_b:
                    raise ValueError(f"Ground-truth mismatch for {scene} in {path_b.name}")
            result = paired_scene_ap_bootstrap(data_a[band], data_b[band], n_resamples=2000, seed=42)
            # Stable score ties can be ordered differently when detections are pooled by scene.
            csv_a = 100 * float(eval_a[f"{band}_ap50_95"])
            csv_b = 100 * float(eval_b[f"{band}_ap50_95"])
            row = {
                "split": split, "band": band,
                "method_a": "DS-Rank M=5", "method_b": label,
                "ap_a_pct": round(100 * result["ap_a"], 3),
                "ap_b_pct": round(100 * result["ap_b"], 3),
                "delta_ap_pp": round(result["delta_ap_pp"], 3),
                "ci95_lo_pp": round(result["ci95_pp"][0], 3),
                "ci95_hi_pp": round(result["ci95_pp"][1], 3),
                "p_two_sided": round(result["p_two_sided"], 4),
                "n_scenes": result["n_scenes"],
                "checkpoint": checkpoint,
                "checkpoint_rule": "primary final-epoch EMA" if checkpoint == "last" else "sensitivity monitor-selected EMA",
                "n_resamples": result["n_resamples"],
                "bootstrap_seed": 42,
                "eval_ap_a_pct": round(csv_a, 6),
                "eval_ap_b_pct": round(csv_b, 6),
                "eval_delta_ap_pp": round(csv_a - csv_b, 6),
                "checkpoint_sha256_a": eval_a["checkpoint_sha256"],
                "checkpoint_sha256_b": eval_b["checkpoint_sha256"],
                "scene_matches_a": path_a.name,
                "scene_matches_b": path_b.name,
            }
            rows.append(row)
            print(checkpoint, split, method, band, row["delta_ap_pp"],
                  (row["ci95_lo_pp"], row["ci95_hi_pp"]), flush=True)
        del data_b
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    args = parser.parse_args()
    tasks = [(checkpoint, split) for checkpoint in CHECKPOINTS for split in SPLITS]
    if args.workers == 1:
        groups = [run_group(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            groups = list(executor.map(run_group, tasks))
    rows = [row for group in groups for row in group]
    for split, legacy in zip(SPLITS, ("official_val", "testdev"), strict=True):
        previous = json.loads((OUT / f"paired_ap_ds_m5_vs_dense992_{legacy}.json").read_text())
        current = [
            row for row in rows if row["checkpoint"] == "best" and row["split"] == split
            and row["method_b"] == "Dense 992 static"
        ]
        for old, new in zip(previous, current, strict=True):
            if any(new[key] != value for key, value in old.items()):
                raise ValueError(f"Archived Dense 992 comparison failed verification on {split}: {old} vs {new}")
    stem = OUT / "paired_ap_all_controlled"
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
