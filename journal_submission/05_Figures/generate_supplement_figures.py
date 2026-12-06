"""Copy the six paper figures and render the three Map-YOLO journal supplements."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
from pathlib import Path
from statistics import median
from tempfile import NamedTemporaryFile, TemporaryDirectory


OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
PAPER = ROOT / "paper/figures"
EXPERIMENTS = OUT.parent / "04_Experiment_Results"
BUDGETS = (0, 1, 2, 4, 6, 8)
TIERS = ("Mid-Res (1600-2499 px)", "Ultra-Res (2500-4500 px)")
METHODS = {
    "Full-640": ("Full-640", "#566573", "s", "//"),
    "Full-1280": ("Full-1280", "#0072B2", "D", "//"),
    "RB8 (640 px, K=4)": ("RB8 (K=4)", "#009E73", "o", ""),
    "RB8 (640 px, K=8)": ("RB8 (K=8)", "#117864", "^", ".."),
    "Full SAHI-640 / NMS": ("Full SAHI-640", "#D55E00", "v", "\\\\"),
}
LATENCY_METHODS = {
    "B2_T0_640@1280": "Full-1280\n(T0_640)",
    "RB7_p3_cluster_pack672_SniperNWD": "RB7",
    "RB8_p3_cluster_pack960_SniperNWD": "RB8",
    "seq_4x640": "Sequential-4",
}
LATENCY_STAGES = (
    ("decode_ms", "Decode", "#B5BEC5", ""),
    ("scout_cg_ms", "Scout CG", "#4E8AC1", ""),
    ("p3_selector_ms", "P3 + selector", "#E9AA49", "//"),
    ("packing_sniper_cg_ms", "Packing + Sniper CG", "#1B9E77", ""),
    ("unpack_fusion_ms", "Unpack + fusion", "#B578A4", ".."),
    ("other_overhead_ms", "Other overhead", "#E6E9EB", ""),
)
CASE_TITLES = {
    "scout_disappearance": "Scout miss and partial crop",
    "p3_background_clutter": "P3 background clutter",
    "k4_budget_overflow": "Four-window budget overflow",
    "tiny_crowding": "Overlapping tiny objects",
    "refine_boundary_shift": "Refinement shifts a Scout box",
    "full1280_wins": "Full-1280 recovers more tiny targets",
}
STYLE = {
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 8.0,
    "axes.titlesize": 8.6, "axes.labelsize": 8.0, "xtick.labelsize": 7.3, "ytick.labelsize": 7.3,
    "legend.fontsize": 6.9, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "grid.color": "#DDE3E6", "grid.linewidth": 0.55, "savefig.facecolor": "white",
    "mathtext.fontset": "dejavuserif",
}


def copy_originals():
    pairs = []
    for number in range(1, 7):
        files = sorted(path for path in PAPER.glob(f"fig{number}*")
                       if re.match(rf"^fig{number}(?:_|\.)", path.name) and path.suffix in (".pdf", ".png"))
        if len(files) != 2 or {path.suffix for path in files} != {".pdf", ".png"} or files[0].stem != files[1].stem:
            raise ValueError(f"Expected exactly one PDF/PNG pair for fig{number} under {PAPER}")
        pairs.extend(files)
    for source in pairs:
        if source.resolve() == (OUT / source.name).resolve():
            raise ValueError(f"A figure destination points to the frozen original: {source.name}")
        # Publish a fresh file, preserving source metadata even when the output already exists.
        with NamedTemporaryFile(dir=OUT, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            shutil.copy2(source, temporary)
            temporary.replace(OUT / source.name)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Copied {len(pairs)} original figure files to {OUT}", flush=True)


def read_csv(name):
    with (EXPERIMENTS / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def index_rows(rows, key):
    indexed = {}
    for row in rows:
        identity = key(row)
        if identity in indexed:
            raise ValueError(f"Duplicate figure input row: {identity}")
        indexed[identity] = row
    return indexed


def percent(row, key):
    return 100 * float(row[key])


def save_both(fig, stem, plt):
    for suffix in (".pdf", ".png"):
        with NamedTemporaryFile(dir=OUT, suffix=suffix, delete=False) as stream:
            temporary = Path(stream.name)
        try:
            fig.savefig(temporary, dpi=300, facecolor="white")
            temporary.replace(OUT / f"{stem}{suffix}")
        finally:
            temporary.unlink(missing_ok=True)
    plt.close(fig)
    print(f"Saved {stem}.pdf and {stem}.png", flush=True)


def figure7(plt, budget, dota):
    import numpy as np
    from matplotlib.ticker import MaxNLocator

    fig = plt.figure(figsize=(7.16, 3.05), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=(1.07, 1), height_ratios=(1, 1))
    top = fig.add_subplot(grid[0, 0])
    bottom = fig.add_subplot(grid[1, 0], sharex=top)
    right = fig.add_subplot(grid[:, 1])
    top.set_title("(a) VisDrone window budget", loc="left", pad=34)
    bottom.set(xlabel="Window budget $K$", ylabel="Tiny AP50:95 (%)", xticks=BUDGETS)
    top.set_ylabel("Missed-tiny coverage (%)")
    top.tick_params(axis="x", labelbottom=False, bottom=False)
    top.plot(BUDGETS, [percent(budget[k, "CTCF"], "coverage") for k in BUDGETS], color="#566573",
             linestyle="--", marker="D", markersize=3.0, linewidth=1.15)
    for fusion, color, marker, line in (("CTCF", "#009E73", "o", "-"), ("NMS", "#0072B2", "s", "--")):
        bottom.plot(BUDGETS, [percent(budget[k, fusion], "tiny_ap50_95") for k in BUDGETS],
                    label=fusion, color=color, marker=marker, markersize=3.5, linewidth=1.2, linestyle=line)
    ratios = top.secondary_xaxis("top")
    ratios.set_xticks(BUDGETS, [f"{percent(budget[k, 'CTCF'], 'highres_pixel_ratio'):.0f}" for k in BUDGETS])
    ratios.set_xlabel(r"Nominal crop-to-frame ratio $\rho_{\mathrm{px}}$ (%)", fontsize=7.0)
    bottom.legend(loc="upper left", ncol=2, frameon=False, handlelength=1.5)
    for axis in (top, bottom):
        axis.yaxis.set_major_locator(MaxNLocator(nbins=4))
        axis.set_ylim(bottom=0)
        axis.grid(axis="y")
        axis.set_axisbelow(True)

    x = np.arange(len(TIERS))
    width = 0.19
    methods = [key for key in METHODS if key != "Full-640"]
    for index, key in enumerate(methods):
        label, color, _, hatch = METHODS[key]
        y = [percent(dota[tier, key], "tiny_ap50_95") for tier in TIERS]
        right.bar(x + (index - (len(methods) - 1) / 2) * width, y, width * 0.9, color=color,
                  hatch=hatch, edgecolor="#263746", linewidth=0.45, label=label, zorder=3)
    tier_labels = [f"{label} px\n({dota[tier, methods[0]]['images']} images)"
                   for label, tier in zip(("1600–2499", "2500–4500"), TIERS, strict=True)]
    right.set_title("(b) DOTA-v1.0 resolution tiers", loc="left")
    right.set(ylabel="Tiny vehicle AP50:95 (%)", xticks=x, xticklabels=tier_labels, ylim=(0, None))
    right.grid(axis="y")
    right.yaxis.set_major_locator(MaxNLocator(nbins=5))
    right.set_ylim(top=right.get_ylim()[1] * 1.25)
    right.legend(loc="upper center", ncol=2, frameon=False, handlelength=1.25, columnspacing=0.9)
    save_both(fig, "fig7_k_budget_and_dota_scaling", plt)


def figure8(plt, budget, dota, audit):
    import numpy as np
    from matplotlib.lines import Line2D

    timing = index_rows((row for row in audit if row["evidence"] == "cudagraph_timing"
                         and row["timing_precision"] == "FP16"), lambda row: row["method"])
    figure, (latency, comparison) = plt.subplots(1, 2, figsize=(7.16, 3.22), layout="constrained",
                                                 gridspec_kw=dict(width_ratios=(1, 1.15)))
    y = np.arange(len(LATENCY_METHODS))
    left = np.zeros(len(y))
    for key, label, color, hatch in LATENCY_STAGES:
        values = np.asarray([float(timing[method][key]) for method in LATENCY_METHODS])
        latency.barh(y, values, left=left, height=0.6, color=color, hatch=hatch,
                     edgecolor="#263746", linewidth=0.35, label=label, zorder=3)
        left += values
    mid = [float(timing[method]["e2e_median_ms"]) for method in LATENCY_METHODS]
    tail = [float(timing[method]["e2e_p90_ms"]) for method in LATENCY_METHODS]
    latency.scatter(mid, y, marker="D", s=14, facecolor="white", edgecolor="#17222E", linewidth=0.7,
                    label="E2E median", zorder=4)
    latency.scatter(tail, y, marker="|", s=58, color="#17222E", linewidth=1.1, label="E2E P90", zorder=4)
    latency.set(title="(a) CUDA Graph latency", xlabel="Time per frame (ms)", yticks=y,
                yticklabels=list(LATENCY_METHODS.values()), xlim=(0, max(tail) * 1.08))
    latency.title.set_position((0.5, 1.0))
    latency.invert_yaxis()
    latency.grid(axis="x")
    latency.legend(loc="upper center", bbox_to_anchor=(0.5, -0.19), frameon=False, ncol=2,
                   handlelength=1.2, columnspacing=0.8, fontsize=6.4, title="Stacked stages are trial means",
                   title_fontsize=6.6)

    vis_rows = [budget[k, "CTCF"] for k in BUDGETS]
    dota_rows = [dota["Overall", key] for key in METHODS]
    costs = [float(row["est_gflops"]) for row in vis_rows] + [float(row["gflops"]) for row in dota_rows]

    def marker_area(gflops):
        return 13 + 69 * gflops / max(costs)

    vis_x = [float(row["highres_pixel_ratio"]) for row in vis_rows]
    vis_y = [percent(row, "tiny_recall") for row in vis_rows]
    comparison.plot(vis_x, vis_y, color="#0072B2", linewidth=1.0, zorder=2)
    comparison.scatter(vis_x, vis_y, s=[marker_area(cost) for cost in costs[:len(vis_rows)]], color="#0072B2",
                       edgecolor="white", linewidth=0.55, zorder=4)
    for index in (0, 3, len(BUDGETS) - 1):
        comparison.annotate(f"K={BUDGETS[index]}", (vis_x[index], vis_y[index]), xytext=(3, 5),
                            textcoords="offset points", color="#005583", fontsize=6.4)
    for (method, (_, color, marker, _)), row in zip(METHODS.items(), dota_rows, strict=True):
        comparison.scatter(float(row["highres_pixel_ratio"]), percent(row, "tiny_recall"),
                           s=marker_area(float(row["gflops"])), marker=marker,
                           facecolor=color, edgecolor="#22313F", linewidth=0.55, zorder=3)
    datasets = [Line2D([], [], marker="o", color="#0072B2", markersize=4.5, label="VisDrone CTCF")]
    datasets += [Line2D([], [], marker=marker, linestyle="none", color=color, markersize=4.5, label=label)
                 for label, color, marker, _ in METHODS.values()]
    legend = comparison.legend(handles=datasets, loc="upper center", bbox_to_anchor=(0.5, -0.19),
                               frameon=False, ncol=3, handlelength=0.9, columnspacing=0.65, fontsize=6.2)
    comparison.add_artist(legend)
    scale = sorted(set(round(cost, 1) for cost in (min(costs), median(costs), max(costs))))
    size_handles = [comparison.scatter([], [], s=marker_area(cost), facecolor="none", edgecolor="#566573",
                                       linewidth=0.65, label=f"{cost:g}") for cost in scale]
    comparison.legend(handles=size_handles, title="GFLOPs", title_fontsize=6.4, loc="lower right",
                      frameon=True, framealpha=0.95, fontsize=6.2, labelspacing=0.4, borderpad=0.45)
    comparison.set(title="(b) High-resolution pixel allocation",
                   xlabel=r"Source pixel ratio $\rho_{\mathrm{px}}$", ylabel="Tiny recall (%)", ylim=(0, None))
    comparison.grid(axis="both")
    comparison.set_axisbelow(True)
    save_both(figure, "fig8_stage_latency_and_pixel_ratio", plt)


def focus_region(case):
    width, height = case["width"], case["height"]
    selected = set(case["highlight_gt_ids"])
    boxes = [row["xyxy"] for row in case["ground_truth"] if row["id"] in selected]
    boxes.extend(row["xyxy"] for row in case.get("highlight_predictions", ()))
    if "focus_window" in case:
        boxes.append(case["windows"][case["focus_window"]]["xyxy"])
    if not boxes:
        raise ValueError(f"No focus evidence for {case['case']}")
    x1, y1 = min(box[0] for box in boxes), min(box[1] for box in boxes)
    x2, y2 = max(box[2] for box in boxes), max(box[3] for box in boxes)
    span_x, span_y = max(210, (x2 - x1) * 1.23), max(145, (y2 - y1) * 1.26)
    span_x, span_y = max(span_x, 1.55 * span_y), max(span_y, span_x / 1.55)
    span_x, span_y = min(width, span_x), min(height, span_y)
    left = round(min(width - span_x, max(0, (x1 + x2 - span_x) / 2)))
    top = round(min(height - span_y, max(0, (y1 + y2 - span_y) / 2)))
    return left, top, min(width, left + round(span_x)), min(height, top + round(span_y))


def case_annotation(case):
    kind = case["case"]
    if kind == "scout_disappearance":
        return f"{case['covered_missed']} covered misses, {case['neighboring_uncovered_missed']} nearby outside"
    if kind == "p3_background_clutter":
        prior = case["windows"][case["focus_window"]]
        return f"{case['added_false_positives']} added FP, P3 mean {prior['p3_mean']:.3f}"
    if kind == "k4_budget_overflow":
        return f"{case['outside_missed']} tiny misses outside the four windows"
    if kind == "tiny_crowding":
        return f"{case['overlapping_missed']} overlapping, covered tiny misses"
    if kind == "refine_boundary_shift":
        shift = case["shifts"][0]
        return f"{case['lost']} Scout tiny TP lost, IoU {shift['before_iou']:.2f} → {shift['after_iou']:.2f}"
    tps = {name: case["methods"][name]["counts"]["tiny"]["tp"] for name in ("Full-1280", "RB8_CTCF")}
    return f"Tiny TP {tps['Full-1280']} (Full-1280) vs {tps['RB8_CTCF']} (RB8)"


def figure9(plt, manifest, image_root):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from PIL import Image

    cases = index_rows(manifest["cases"], lambda row: row["case"])
    if set(cases) != CASE_TITLES.keys() or len({case["file_name"] for case in cases.values()}) != len(CASE_TITLES):
        raise ValueError("The failure manifest must contain six distinct, prespecified cases")
    image_root = image_root or Path(manifest["protocol"]["source"]["image_root"])
    threshold = manifest["working_conf"]
    fig = plt.figure(figsize=(7.16, 4.15), layout="constrained")
    grid = fig.add_gridspec(3, 3, height_ratios=(1, 1, 0.13))
    ground, scout, rb8, highlight, window, alt = "#56DFF2", "#F8A31B", "#40DB9D", "#FF4545", "#F3F5F7", "#E2A3F3"

    for index, (key, title) in enumerate(CASE_TITLES.items()):
        axis = fig.add_subplot(grid[index // 3, index % 3])
        case = cases[key]
        region = focus_region(case)
        left, top, right, bottom = region
        path = image_root / case["file_name"]
        with Image.open(path) as original:
            if original.size != (case["width"], case["height"]):
                raise ValueError(f"Image dimensions differ from the failure manifest: {path}")
            axis.imshow(original.crop(region).convert("RGB"), extent=(left, right, bottom, top), interpolation="nearest")

        def box(xyxy, color, linestyle, width, opacity=1):
            x, y, x2, y2 = xyxy
            if max(x, left) < min(x2, right) and max(y, top) < min(y2, bottom):
                axis.add_patch(Rectangle((x, y), x2 - x, y2 - y, fill=False, edgecolor=color,
                                         linestyle=linestyle, linewidth=width, alpha=opacity, clip_on=True))

        for crop in case["windows"]:
            box(crop["xyxy"], window, ":", 0.8, 0.85)
        for row in case["ground_truth"]:
            if not row["ignored"]:
                box(row["xyxy"], ground, "-", 0.55, 0.85)
        for name, color, linestyle in (("Full-512", scout, "--"), ("RB8_CTCF", rb8, "-")):
            for row in case["methods"][name]["predictions"]:
                if row["confidence"] >= threshold:
                    box(row["xyxy"], color, linestyle, 0.65, 0.90)
        targets = set(case["highlight_gt_ids"])
        for row in case["ground_truth"]:
            if row["id"] in targets:
                box(row["xyxy"], highlight, "-", 0.95)
        for row in case.get("highlight_predictions", ()):
            box(row["xyxy"], highlight, "-", 1.05)
        for shift in case.get("shifts", ()):
            box(shift["after"], alt, "-.", 1.05)
        if key == "full1280_wins":
            for identity in targets:
                match = case["methods"]["Full-1280"]["tiny_matches"][str(identity)]
                box(match["xyxy"], alt, "-.", 0.85)
        axis.set(xlim=(left, right), ylim=(bottom, top), xticks=[], yticks=[])
        axis.set_axis_off()
        axis.set_title(f"({chr(97 + index)}) {title}\n{case['file_name']}\n{case_annotation(case)}",
                       fontsize=6.65, loc="left", linespacing=1.12)

    legend_axis = fig.add_subplot(grid[2, :])
    legend_axis.set_axis_off()
    entries = ((ground, "-", "Ground truth"), (scout, "--", "Scout"), (rb8, "-", "RB8 CTCF"),
               (highlight, "-", "Highlighted error"), ("#64717A", ":", "Crop window"),
               ("#9B548E", "-.", "Refine / Full-1280"))
    legend_axis.legend(handles=[Line2D([], [], color=color, linestyle=line, label=label, linewidth=1.1)
                                for color, line, label in entries],
                       loc="center", ncol=len(entries), frameon=False, handlelength=1.3, columnspacing=0.8)
    save_both(fig, "fig9_failure_cases", plt)


def render(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with matplotlib.rc_context(STYLE):
        if args.only in ("all", "fig7", "fig8"):
            budget = index_rows(read_csv("k_budget_sensitivity.csv"), lambda row: (int(row["K"]), row["fusion"]))
            dota = index_rows(read_csv("dota_resolution_stratified.csv"), lambda row: (row["tier"], row["method"]))
        if args.only in ("all", "fig7"):
            figure7(plt, budget, dota)
        if args.only in ("all", "fig8"):
            figure8(plt, budget, dota, read_csv("complete_resource_and_metrics_audit.csv"))
        if args.only in ("all", "fig9"):
            manifest = json.loads((EXPERIMENTS / "failure_cases_manifest.json").read_text(encoding="utf-8"))
            figure9(plt, manifest, args.official_image_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("all", "originals", "fig7", "fig8", "fig9"), default="all")
    parser.add_argument("--official-image-root", type=Path, help="Override the VisDrone path in the failure manifest")
    args = parser.parse_args()
    if args.only in ("all", "originals"):
        copy_originals()
    if args.only != "originals":
        with TemporaryDirectory(prefix=".matplotlib-", dir=OUT) as runtime:
            os.environ["MPLCONFIGDIR"] = runtime
            render(args)


if __name__ == "__main__":
    main()
