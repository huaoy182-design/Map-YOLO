"""Compute 2,000-draw paired cluster bootstrap 95% CIs for DS latency (P90/Median) and scene-level AP."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "revision/shared/scripts"))
from paired_bootstrap import paired_p90_bootstrap, paired_scene_ap_bootstrap

OUT_DIR = ROOT / "revision/DS/results/paired_stats"


def run_timing_bootstrap():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads((ROOT / "revision/DS/results/equal_compute_screen/resource_and_timing_screen.json").read_text(encoding="utf-8"))
    trials = data["trials"]

    pairs = [
        ("DS_Rank_M5", "Dense_992_static"),
        ("DS_Rank_M5", "Dense_1024_static"),
        ("DS_Rank_M5", "Dense_1280_static"),
        ("DS_Rank_M5", "Dense_1280_auto"),
        ("DS_Rank_M6", "Dense_1088_static"),
        ("DS_Rank_M6", "Dense_1280_static"),
        ("DS_Rank_M8", "Dense_1152_static"),
        ("DS_Rank_M8", "Dense_1280_static"),
        ("Dense_1280_static", "Dense_1280_auto"),
    ]
    rows = []
    for a_name, b_name in pairs:
        ta, tb = trials[a_name], trials[b_name]
        # Align by (image, repeat)
        map_a = {(r["image"], r["repeat"]): r for r in ta}
        map_b = {(r["image"], r["repeat"]): r for r in tb}
        keys = sorted(set(map_a) & set(map_b))
        group_ids = [k[0] for k in keys]  # cluster by image so repeats stay paired
        for metric in ("graph_forward_ms", "e2e_ms"):
            va = np.array([map_a[k][metric] for k in keys], dtype=np.float64)
            vb = np.array([map_b[k][metric] for k in keys], dtype=np.float64)
            res = paired_p90_bootstrap(va, vb, group_ids=group_ids, n_resamples=2000, seed=42)
            row = {
                "method_a": a_name,
                "method_b": b_name,
                "metric": metric,
                "p90_a_ms": round(res["p90_a_ms"], 3),
                "p90_b_ms": round(res["p90_b_ms"], 3),
                "delta_p90_ms": round(res["delta_p90_ms"], 3),
                "delta_p90_ci95_lo": round(res["delta_p90_ci95"][0], 3),
                "delta_p90_ci95_hi": round(res["delta_p90_ci95"][1], 3),
                "p_two_sided": round(res["delta_p90_p_two_sided"], 4),
                "median_a_ms": round(res["median_a_ms"], 3),
                "median_b_ms": round(res["median_b_ms"], 3),
                "delta_median_ms": round(res["delta_median_ms"], 3),
                "delta_median_ci95_lo": round(res["delta_median_ci95"][0], 3),
                "delta_median_ci95_hi": round(res["delta_median_ci95"][1], 3),
            }
            rows.append(row)
            if metric == "graph_forward_ms":
                print(
                    f"  {a_name:18s} vs {b_name:18s} | dP90={row['delta_p90_ms']:+6.3f} ms "
                    f"[{row['delta_p90_ci95_lo']:+.3f}, {row['delta_p90_ci95_hi']:+.3f}] (p={row['p_two_sided']:.4f})",
                    flush=True,
                )

    with (OUT_DIR / "paired_latency_bootstrap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "paired_latency_bootstrap.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved paired latency bootstrap to {OUT_DIR / 'paired_latency_bootstrap.csv'}")


def _convert_scene_json(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for band in ("all", "tiny"):
        out[band] = {}
        for sc, kd in raw[band].items():
            out[band][sc] = {}
            for k, v in kd.items():
                out[band][sc][k] = {
                    "gt": int(v["gt"]),
                    "scores": np.asarray(v["scores"], dtype=np.float64),
                    "tp": np.asarray(v["tp"], dtype=np.uint8),
                }
    return out


def run_ap_bootstrap(file_a: Path, label_a: str, file_b: Path, label_b: str, split: str, out_json: Path | None = None):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sa = _convert_scene_json(file_a)
    sb = _convert_scene_json(file_b)
    results = []
    for band in ("all", "tiny"):
        res = paired_scene_ap_bootstrap(sa[band], sb[band], n_resamples=2000, seed=42)
        row = {
            "split": split,
            "band": band,
            "method_a": label_a,
            "method_b": label_b,
            "ap_a_pct": round(res["ap_a"] * 100.0, 3),
            "ap_b_pct": round(res["ap_b"] * 100.0, 3),
            "delta_ap_pp": round(res["delta_ap_pp"], 3),
            "ci95_lo_pp": round(res["ci95_pp"][0], 3),
            "ci95_hi_pp": round(res["ci95_pp"][1], 3),
            "p_two_sided": round(res["p_two_sided"], 4),
            "n_scenes": res["n_scenes"],
        }
        results.append(row)
        print(
            f"  [{split} {band:4s}] {label_a} vs {label_b}: {row['ap_a_pct']:.2f}% vs {row['ap_b_pct']:.2f}% | "
            f"delta={row['delta_ap_pp']:+.2f} pp [{row['ci95_lo_pp']:+.2f}, {row['ci95_hi_pp']:+.2f}] (p={row['p_two_sided']:.4f})",
            flush=True,
        )
    if out_json:
        out_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing", action="store_true")
    p.add_argument("--ap-a", type=Path)
    p.add_argument("--label-a", default="A")
    p.add_argument("--ap-b", type=Path)
    p.add_argument("--label-b", default="B")
    p.add_argument("--split", default="official_val")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if args.timing:
        run_timing_bootstrap()
    if args.ap_a and args.ap_b:
        run_ap_bootstrap(args.ap_a, args.label_a, args.ap_b, args.label_b, args.split, args.out)


if __name__ == "__main__":
    main()
