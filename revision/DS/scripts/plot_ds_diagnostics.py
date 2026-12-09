"""Generate verified publication-grade vector figures for Paper 1 (Map-YOLO-DS, IEEE TCSVT).

Outputs (PDF + 300 DPI PNG):
1. revision/DS/paper/figures/fig_ds_profiling.{pdf,png}:
   - Panel (a): Counted GFLOPs vs Isolated Peak VRAM (Allocated & Reserved MiB) comparing
     Auto-Rect Dense (2 graphs), Static Single-Graph Dense (1 graph), and DS-Rank M=4,5,6,8 (1 graph).
   - Panel (b): Counted GFLOPs vs Paired FP16 CUDA Graph Forward P90 Latency (ms), honestly
     showing kernel-chain overhead of dual-scale sparse vs equal-compute static Dense.
2. revision/DS/paper/figures/fig_ds_bottleneck.{pdf,png}:
   - Panel (a): Mutually exclusive failure taxonomy of the 10,320 'selected & missed' tiny targets (M=5).
   - Panel (b): Marginal M=5 -> M=8 decomposition of 1,472 newly selected tiny targets.
   - Panel (c): Identical-budget (M=5, M=6) selector controls (Random, Train Spatial Prior,
     DS-Rank Gate, Offline GT Oracle) & Inference-only Disjoint Toggle (Iso-FP Tiny Recall & Tiny AP).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "revision/DS/paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.3,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_profiling():
    csv_path = ROOT / "revision/DS/results/equal_compute_screen/resource_and_timing_screen.csv"
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))

    auto = [r for r in rows if r["method"].endswith("_auto")]
    static = [r for r in rows if r["method"].endswith("_static")]
    ds = [r for r in rows if r["method"].startswith("DS_Rank_")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), dpi=300)

    # Panel (a): GFLOPs vs Peak Reserved & Allocated VRAM
    ax1.plot([float(r["counted_gflops"]) for r in auto], [float(r["peak_reserved_mib"]) for r in auto],
             "o--", color="#94a3b8", lw=1.2, ms=4, label="Dense Auto-Rect Res. (2 graphs)")
    ax1.plot([float(r["counted_gflops"]) for r in static], [float(r["peak_reserved_mib"]) for r in static],
             "s-", color="#1d4ed8", lw=1.6, ms=4.8, label="Dense Static Res. (1 graph)")
    ax1.plot([float(r["counted_gflops"]) for r in ds], [float(r["peak_reserved_mib"]) for r in ds],
             "D-", color="#dc2626", lw=1.7, ms=5.2, label="DS-Rank M=4..8 Res. (1 graph)")
    ax1.plot([float(r["counted_gflops"]) for r in static], [float(r["peak_allocated_mib"]) for r in static],
             "s:", color="#60a5fa", lw=1.1, ms=3.5, label="Dense Static Alloc.")
    ax1.plot([float(r["counted_gflops"]) for r in ds], [float(r["peak_allocated_mib"]) for r in ds],
             "D:", color="#f87171", lw=1.1, ms=3.5, label="DS-Rank Alloc.")

    # Annotate key comparison points cleanly without overlapping markers
    ax1.annotate("Auto 1280\n(278 MiB, 2g)", xy=(13.584, 278), xytext=(9.4, 266),
                 fontsize=6.8, color="#475569", arrowprops=dict(arrowstyle="->", lw=0.7, color="#64748b"))
    ax1.annotate("Static 1280\n(168 MiB, 1g)", xy=(13.340, 168), xytext=(10.2, 108),
                 fontsize=6.8, color="#1d4ed8", arrowprops=dict(arrowstyle="->", lw=0.7, color="#1d4ed8"))
    ax1.annotate("DS M=5\n(168 MiB)", xy=(8.137, 168), xytext=(6.2, 92),
                 fontsize=6.8, color="#dc2626", arrowprops=dict(arrowstyle="->", lw=0.7, color="#dc2626"))
    ax1.annotate("Static 992\n(144 MiB)", xy=(8.017, 144), xytext=(3.4, 118),
                 fontsize=6.8, color="#1d4ed8", arrowprops=dict(arrowstyle="->", lw=0.7, color="#1d4ed8"))

    ax1.set_xlabel("Counted Compute (GFLOPs)")
    ax1.set_ylabel("Isolated Peak GPU Memory (MiB)")
    ax1.set_title("(a) Memory Footprint: 1-Graph vs. 2-Graph Control", fontweight="bold")
    ax1.grid(True, ls="--", lw=0.45, alpha=0.45)
    ax1.set_ylim(25, 325)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, ncol=1, fontsize=6.1)

    # Panel (b): GFLOPs vs Graph Forward P90 Latency
    ax2.plot([float(r["counted_gflops"]) for r in auto], [float(r["graph_p90_ms"]) for r in auto],
             "o--", color="#94a3b8", lw=1.2, ms=4, label="Dense Auto-Rect (2 graphs)")
    ax2.plot([float(r["counted_gflops"]) for r in static], [float(r["graph_p90_ms"]) for r in static],
             "s-", color="#1d4ed8", lw=1.6, ms=4.8, label="Dense Static (1 graph)")
    ax2.plot([float(r["counted_gflops"]) for r in ds], [float(r["graph_p90_ms"]) for r in ds],
             "D-", color="#dc2626", lw=1.7, ms=5.2, label="DS-Rank M=4..8 (1 graph)")

    for r in ds:
        m = r["method"].split("_")[-1]
        dy = 6 if m != "M5" else 7
        ax2.annotate(m, (float(r["counted_gflops"]), float(r["graph_p90_ms"])),
                     textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6.8, color="#b91c1c")
    for label, name, dx, dy in [("992", "Dense_992_static", -14, 5), ("1024", "Dense_1024_static", 13, 6), ("1280", "Dense_1280_static", -6, -12)]:
        rr = next(x for x in static if x["method"] == name)
        ax2.annotate(label, (float(rr["counted_gflops"]), float(rr["graph_p90_ms"])),
                     textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=6.8, color="#1d4ed8")

    ax2.axvline(8.137, color="#dc2626", ls=":", lw=0.8, alpha=0.6)
    ax2.text(3.3, 2.55, "Equal-FLOPs\n(~8.1 GF)", fontsize=6.7, color="#991b1b")
    ax2.annotate("", xy=(8.1, 2.65), xytext=(5.9, 2.65), arrowprops=dict(arrowstyle="->", lw=0.65, color="#991b1b"))
    ax2.set_xlabel("Counted Compute (GFLOPs)")
    ax2.set_ylabel("FP16 CUDA Graph Forward P90 (ms)")
    ax2.set_title("(b) Paired GPU Kernel Latency vs. FLOPs", fontweight="bold")
    ax2.grid(True, ls="--", lw=0.45, alpha=0.45)
    ax2.set_ylim(0.85, 3.95)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.94, fontsize=6.6)

    fig.tight_layout(pad=0.8)
    fig.savefig(FIG_DIR / "fig_ds_profiling.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ds_profiling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_ds_profiling.{pdf,png}")


def plot_bottleneck():
    data = json.loads((ROOT / "revision/DS/results/bottleneck_audit/bottleneck_report_official_val.json").read_text(encoding="utf-8"))
    m5 = data["bottleneck_by_budget"]["M5"]
    tax = m5["selected_missed_failure_taxonomy"]
    marg = data["marginal_M5_to_M8"]
    ctrls = [r for r in data["selector_and_disjoint_controls"] if r["budget"] == 5]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(7.15, 2.55), dpi=300,
                                        gridspec_kw={"width_ratios": [1.25, 0.95, 1.25]})

    # Panel (a): Failure taxonomy of 10,320 selected & missed tiny targets (M=5)
    items = [
        ("Low Score\n(Same Cls)", tax["low_score_same_cls"], "#2563eb"),
        ("Wrong Class\n(IoU>=0.5)", tax["wrong_class_at_iou50"], "#7c3aed"),
        ("Loc. Offset\n(Interior)", tax["localization_offset"], "#f59e0b"),
        ("No Candidate\n(Interior)", tax["no_candidate"], "#64748b"),
        ("Tile Border\n(All Modes)", tax["tile_boundary_and_loc_offset"] + tax["tile_boundary_no_candidate"], "#10b981"),
        ("NMS / Match\nConflict", tax["nms_suppressed_or_match_conflict"], "#ef4444"),
    ]
    total_sm = sum(v for _, v, _ in items)
    labels = [k for k, _, _ in items][::-1]
    vals = [100.0 * v / total_sm for _, v, _ in items][::-1]
    cols = [c for _, _, c in items][::-1]
    bars = ax1.barh(labels, vals, color=cols, height=0.64, edgecolor="white", lw=0.4)
    for b, v in zip(bars, vals):
        ax1.text(v + 0.9, b.get_y() + b.get_height() / 2, f"{v:.1f}%", va="center", fontsize=6.8)
    ax1.set_xlim(0, 52)
    ax1.set_xlabel("Share of Selected-Missed (%)")
    ax1.set_title("(a) Selected-Missed (n=10,320)", fontweight="bold")
    ax1.grid(axis="x", ls="--", lw=0.45, alpha=0.45)

    # Panel (b): M=5 -> M=8 marginal decomposition (n=1,472 newly selected)
    m_labels = ["Still\nMissed", "Net New\nTP", "Already\nGlob. TP", "Lost\nGlob. TP"]
    m_vals = [
        marg["newly_selected_still_missed"],
        marg["newly_selected_and_gained_tp"],
        marg["newly_selected_already_detected_by_global"],
        marg["newly_selected_and_lost_tp"],
    ]
    m_tot = marg["newly_selected_targets"]
    m_pcts = [100.0 * v / m_tot for v in m_vals]
    m_cols = ["#94a3b8", "#16a34a", "#3b82f6", "#dc2626"]
    b2 = ax2.bar(m_labels, m_pcts, color=m_cols, width=0.56, edgecolor="white", lw=0.4)
    for b, v, raw in zip(b2, m_pcts, m_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%\n({raw})", ha="center", va="bottom", fontsize=6.2)
    ax2.set_ylim(0, 74)
    ax2.tick_params(axis="x", labelsize=6.8)
    ax2.set_ylabel("Share of Newly Covered (%)")
    ax2.set_title("(b) M=5->8 Marginal (n=1,472)", fontweight="bold")
    ax2.grid(axis="y", ls="--", lw=0.45, alpha=0.45)

    # Panel (c): Identical-budget M=5 selector & disjoint controls
    order = [
        ("random_tiles_s42", "Random"),
        ("fixed_train_spatial_prior", "Train\nPrior"),
        ("density_rank_no_disjoint_infer", "DS\nNo-Disj"),
        ("density_rank_gate", "DS-Rank"),
        ("oracle_gt_upper_bound", "GT\nOracle*"),
    ]
    cmap = {r["strategy"]: r for r in ctrls}
    x = np.arange(len(order))
    iso = [cmap[k]["iso_fp_tiny_recall"] * 100.0 for k, _ in order]
    tap = [cmap[k]["tiny_ap50_95"] * 100.0 for k, _ in order]
    w = 0.36
    bars_i = ax3.bar(x - w / 2, iso, width=w, color="#1d4ed8", label="Iso-FP Rec")
    bars_a = ax3.bar(x + w / 2, tap, width=w, color="#ea580c", label="Tiny AP")
    for b, v in zip(bars_i, iso):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, color="#1e3a8a")
    for b, v in zip(bars_a, tap):
        ax3.text(b.get_x() + b.get_width() / 2, v + 0.7, f"{v:.1f}", ha="center", va="bottom", fontsize=6.0, color="#9a3412")
    ax3.set_xticks(x)
    ax3.set_xticklabels([lbl for _, lbl in order], fontsize=6.8)
    ax3.set_ylim(0, 52)
    ax3.set_ylabel("VisDrone official_val (%)")
    ax3.set_title("(c) M=5 Selector & Disjoint Controls", fontweight="bold")
    ax3.grid(axis="y", ls="--", lw=0.45, alpha=0.45)
    ax3.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=2, fontsize=6.2)

    fig.tight_layout(pad=0.65)
    fig.savefig(FIG_DIR / "fig_ds_bottleneck.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_ds_bottleneck.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_ds_bottleneck.{pdf,png}")


if __name__ == "__main__":
    plot_profiling()
    plot_bottleneck()
