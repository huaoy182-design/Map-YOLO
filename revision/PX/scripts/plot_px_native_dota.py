"""Rebuild the native DOTA frontier and paired latency intervals from saved CSVs."""

from __future__ import annotations

import csv
import json
import runpy
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator, ScalarFormatter, StrMethodFormatter


PX = Path(__file__).resolve().parents[1]
RESULTS = PX / "results" / "native_dota_equal_vram"
FIGURES = PX / "paper" / "figures"
REFERENCE = "Seq_SAHI_640_T0_640"
SCOUT = "PX_Scout1024_K12_T0_640_Confirm"
HIER_PREFIX = "PX_Hier2x2_1280_Dyn16_P234_"
HIER = HIER_PREFIX + "Confirm"
FILTER_MIB = 512
SEED = 42
DRAWS = 2000
STRATA = {"all_ge2048": 2048, "stratum_ge4000_all": 4000, "stratum_ge6000_all": 6000}
METHODS = (
    ("Full_1280_Dense", "Full-1280", "#535C65", "o"),
    ("Full_2560_Dense", "Full-2560", "#535C65", "s"),
    (REFERENCE, "Seq-SAHI-640 (T0)", "#9B3B1F", "D"),
    ("FixedGrid_K12_T0_640_Confirm", "Fixed-Grid K12 (T0)", "#73528B", "v"),
    (SCOUT, "PX Scout-1024 K12 (T0)", "#006C59", "^"),
    (HIER, "PX Hier-2×2 (Confirm)", "#145883", "o"),
    (HIER_PREFIX + "OldCTCF", "PX Hier-2×2 (Old CTCF)", "#145883", "P"),
    (HIER_PREFIX + "NMS", "PX Hier-2×2 (NMS)", "#145883", "X"),
)


def read_summary():
    with (RESULTS / "native_dota_summary.csv").open(encoding="utf-8-sig", newline="") as source:
        return {(row["stratum"], row["method"]): row for row in csv.DictReader(source)}


def write_intervals(summary):
    paired_p90 = runpy.run_path(str(PX.parent / "shared" / "scripts" / "paired_bootstrap.py"))[
        "paired_p90_bootstrap"
    ]
    measurements = defaultdict(dict)
    with (RESULTS / "native_dota_per_image.csv").open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            method, scene = row["method"], row["file_name"]
            if scene in measurements[method]:
                raise ValueError(f"Duplicate image {scene} for {method}")
            geometry = tuple(int(row[key]) for key in ("max_side", "width", "height"))
            measurements[method][scene] = (geometry, float(row["compute_total_ms"]))

    reference = measurements[REFERENCE]
    scene_geometry = {scene: values[0] for scene, values in reference.items()}
    for method, rows in measurements.items():
        if {scene: values[0] for scene, values in rows.items()} != scene_geometry:
            raise ValueError(f"Image IDs or dimensions differ for {method}")
    summary_methods = {method for stratum, method in summary if stratum == "all_ge2048"}
    if measurements.keys() != summary_methods:
        raise ValueError("Method coverage differs between the per-image and summary CSVs")

    results = []
    for stratum, threshold in STRATA.items():
        scenes = sorted(scene for scene, geometry in scene_geometry.items() if geometry[0] >= threshold)
        times_b = np.array([reference[scene][1] for scene in scenes])
        for method in (HIER, SCOUT):
            times_a = np.array([measurements[method][scene][1] for scene in scenes])
            result = paired_p90(times_a, times_b, group_ids=scenes, n_resamples=DRAWS, seed=SEED)
            for name, side in ((method, "a"), (REFERENCE, "b")):
                row = summary[stratum, name]
                if len(scenes) != int(row["images"]) or not np.isclose(
                    result[f"p90_{side}_ms"], float(row["compute_p90_ms"]), rtol=0, atol=1e-9
                ):
                    raise ValueError(f"Paired cohort or observed P90 disagrees with summary for {name}, {stratum}")
            results.append({"stratum": stratum, "method_a": method, "method_b": REFERENCE, **result})

    output = {
        "input": "native_dota_per_image.csv",
        "metric": "compute_total_ms",
        "contrast": "P90(method_a) - P90(method_b)",
        "pairing_unit": "native image (file_name)",
        "confidence_level": 0.95,
        "n_resamples": DRAWS,
        "seed": SEED,
        "comparisons": results,
    }
    (RESULTS / "paired_latency_ci.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")


def plot_frontier(summary):
    fig = plt.figure(figsize=(7.15, 3.7), facecolor="white")
    accuracy = fig.add_axes((0.095, 0.56, 0.40, 0.30))
    recall = fig.add_axes((0.095, 0.31, 0.40, 0.22), sharex=accuracy)
    scaling = fig.add_axes((0.61, 0.31, 0.375, 0.55))
    fig.text(0.095, 0.92, "(a) Native accuracy–latency frontier", weight="bold", size=10)
    fig.text(0.61, 0.92, "(b) Scaling with image resolution", weight="bold", size=10)

    for ax in (accuracy, recall, scaling):
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#67727A")
        ax.grid(axis="y", color="#DEE3E7", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=3, width=0.7, pad=3, color="#67727A")

    handles = []
    for method, label, color, marker in METHODS:
        row = summary["all_ge2048", method]
        face = color if float(row["peak_reserved_mib"]) <= FILTER_MIB else "white"
        for ax, metric in ((accuracy, "tiny_ap50_95"), (recall, "tiny_recall")):
            point, = ax.plot(
                float(row["compute_p90_ms"]), 100 * float(row[metric]), label=label,
                marker=marker, markersize=3.4 if ax is recall else 4.8, linestyle="none",
                markerfacecolor=face, markeredgecolor=color, markeredgewidth=0.8,
            )
            if ax is accuracy:
                handles.append(point)

    accuracy.set_ylabel("Tiny AP (%)")
    accuracy.set_ylim(2.5, 5.75)
    accuracy.set_yticks([3, 4, 5])
    accuracy.tick_params(axis="x", bottom=False, labelbottom=False)
    recall.set_ylabel("Tiny recall (%)")
    recall.set_ylim(29, 69)
    recall.set_yticks([30, 45, 60])
    recall.set_xscale("log")
    recall.set_xlim(34, 1060)
    recall.set_xticks([40, 80, 160, 320, 640, 1000])
    recall.xaxis.set_minor_locator(NullLocator())
    recall.xaxis.set_major_formatter(ScalarFormatter())
    recall.set_xlabel("Compute P90 latency (ms, log scale)")

    strata = ("stratum_2048_4095", "stratum_ge4000_all", "stratum_ge6000_all")
    x = np.arange(len(strata))
    for method, label, color, marker, line in (
        (REFERENCE, "Seq-SAHI-640 (T0)", "#9B3B1F", "D", "-"),
        (HIER, "PX Hier-2×2 (Confirm)", "#145883", "o", "--"),
    ):
        rows = [summary[stratum, method] for stratum in strata]
        latency = [float(row["compute_p90_ms"]) for row in rows]
        scaling.plot(x, latency, color=color, linewidth=1.25, linestyle=line, marker=marker,
                     markersize=5, markerfacecolor=color if method == REFERENCE else "white", label=label)
        for index, value, row in zip(x, latency, rows):
            offset = 7 if method == REFERENCE else -8
            scaling.annotate(f"{value:,.1f}\nK = {float(row['mean_windows']):.1f}", (index, value),
                             xytext=(0, offset), textcoords="offset points", ha="center",
                             va="bottom" if offset > 0 else "top", color=color, fontsize=7.4)

    scaling.set_xlim(-0.43, 2.43)
    scaling.set_ylim(0, 1690)
    scaling.set_yticks([0, 400, 800, 1200, 1600])
    scaling.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    counts = [int(summary[stratum, REFERENCE]["images"]) for stratum in strata]
    scaling.set_xticks(x, [f"{label}\n(n = {count})" for label, count in zip(
        ("2048–4095", "≥4000", "≥6000"), counts
    )])
    scaling.set_xlabel("Image max side (px)")
    scaling.set_ylabel("Compute P90 latency (ms)")
    scaling.legend(loc="upper left", frameon=False, fontsize=7.4)

    sahi_6k = summary["stratum_ge6000_all", REFERENCE]
    hier_6k = summary["stratum_ge6000_all", HIER]
    speedup = float(sahi_6k["compute_p90_ms"]) / float(hier_6k["compute_p90_ms"])
    fp_reduction = 1 - float(hier_6k["tiny_fp_per_image"]) / float(sahi_6k["tiny_fp_per_image"])
    scaling.text(1.98, 870, f"{speedup:.2f}× speedup\n{fp_reduction:.1%} fewer tiny FPs",
                 ha="center", va="center", fontsize=7.4)

    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncols=4,
               fontsize=7.5, frameon=False, columnspacing=1.35, handletextpad=0.45)
    stem = FIGURES / "fig_px_native_dota_frontier"
    fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": "Native DOTA-v1.0 accuracy and latency"})
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    plt.close(fig)


def main():
    summary = read_summary()
    write_intervals(summary)
    with plt.rc_context({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "font.size": 8.4, "axes.linewidth": 0.7, "axes.labelpad": 3,
                         "pdf.fonttype": 42, "text.color": "#212D33", "axes.labelcolor": "#212D33"}):
        plot_frontier(summary)


if __name__ == "__main__":
    main()
