"""Generate all 6 IEEE Transactions publication-grade figures (vector PDF + 300-DPI PNG) for Map-YOLO."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.stage1 import Stage1Detector
from map_yolo.semantic_prior import (
    build_prior,
    extract_p3_probs,
    p3_heatmaps,
    select_cluster_windows,
)
from map_yolo.visdrone import effective_scales

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper/figures"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.0,
        "axes.titlesize": 8.6,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.3,
        "ytick.labelsize": 7.3,
        "legend.fontsize": 6.9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save_both(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved: {pdf_path.name} & {png_path.name}")


def gen_fig1_teaser() -> None:
    wf_rows = [
        r
        for r in read_csv(ROOT / "runs/step1_ctcf/waterfall/waterfall_table.csv")
        if r["split"] == "official_val" and r["budget"] == "C-8"
    ]
    wf = wf_rows[0]
    td_q = {r["method"]: r for r in read_csv(ROOT / "runs/route_b/final/frozen_testdev_summary.csv")}
    td_t = {r["method"]: r for r in read_csv(ROOT / "runs/route_b/final/frozen_testdev_timing.csv")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.02, 1.08]})

    # (a) Four-Stage Loss Waterfall on official_val (C-8)
    stages = [
        "Missed\nTiny GT",
        "S2: Window\nCovered",
        "S3a: Crop\nLocalized",
        "S3b: Conf\n>=0.25",
        "S4: Legacy\nFusion",
        "S4: CTCF\n(lost=0)",
    ]
    counts = [
        int(wf["n_missed"]),
        int(wf["s2_covered"]),
        int(wf["s3a_crop_any_conf_same_cls"]),
        int(wf["s3b_crop_work_recognized"]),
        int(wf["s4_legacy_fused_recovered"]),
        int(wf["s4_ctcf_recovered"]),
    ]
    colors = ["#5D6D7E", "#5499C7", "#48C9B0", "#F39C12", "#C0392B", "#1B9E77"]
    x = np.arange(len(stages))
    bars = ax1.bar(x, counts, width=0.62, color=colors, edgecolor="#2C3E50", linewidth=0.5, zorder=3)
    for bx, c in zip(bars, counts):
        ax1.text(
            bx.get_x() + bx.get_width() / 2,
            c + 380,
            f"{c:,}",
            ha="center",
            va="bottom",
            fontsize=6.8,
            fontweight="bold" if c in (2201, 2466) else "normal",
        )

    ghost = int(wf["ghost_suicide_count"])
    total_lost = counts[3] - counts[4]
    ghost_pct = 100.0 * ghost / max(1, total_lost)
    ax1.annotate(
        f"Ghost-box suicide:\n{ghost:,}/{total_lost:,} ({ghost_pct:.1f}%)\nof fusion loss",
        xy=(4, counts[4] + 200),
        xytext=(2.55, 12800),
        arrowprops={"arrowstyle": "->", "color": "#C0392B", "lw": 0.9},
        fontsize=6.7,
        color="#922B21",
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.22", "fc": "#FDEDEC", "ec": "#C0392B", "lw": 0.6},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(stages, fontsize=6.5)
    ax1.set_ylim(0, 20800)
    ax1.set_ylabel("Tiny Objects Count (official_val)")
    ax1.set_title("(a) Four-Stage Loss Waterfall & Ghost Suicide")
    ax1.grid(axis="y", alpha=0.28, linestyle="--")

    # (b) Untouched VisDrone-test-dev (1,610 images) Iso-FP Recall vs P90 Latency
    ref_fp = float(td_q["B2_T0_1280@1280"]["ref_tiny_fp_per_image"])
    pts = [
        ("B0_T0_640@512", "Full-512", "s", "#566573", (6, -3)),
        ("B1_T0_640@640", "Full-640", "s", "#566573", (6, -3)),
        ("B2_T0_640@1280", "Full-1280 (T0_640)", "s", "#34495E", (6, -10)),
        ("B2_T0_1280@1280", "Full-1280 (T0_1280)", "s", "#C0392B", (6, 4)),
        ("RB7_Sniper_pack672_CTCF", "RB7 (7.99G,\nP90=23.0ms)", "o", "#1B9E77", (-44, -22)),
        ("G2_Sniper_p3_pack960_CTCF", "RB8 (P90=26.6ms)", "o", "#117864", (-54, 7)),
        ("G2_Sniper_p3_pack960_SCAHI_f13", "P3-pack960+SCAHI\n(AP=8.55%)", "D", "#1F618D", (-48, -22)),
        ("G3_T0_sahi640_NMS", "SAHI-640+NMS", "^", "#D35400", (-52, 8)),
        ("G3_T0_sahi640_SCAHI_f13", "SAHI-640+\nSCAHI", "^", "#873600", (-26, -22)),
    ]
    for key, label, marker, color, (dx, dy) in pts:
        px = float(td_t[key]["p90_ms"])
        py = 100.0 * float(td_q[key]["tiny_recall_at_tiny_fp_ref"])
        ax2.scatter(px, py, s=38, marker=marker, color=color, zorder=4)
        ax2.annotate(
            label,
            (px, py),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.4,
            color=color,
            fontweight="bold" if ("RB" in label or "T0_1280" in label) else "normal",
        )

    ax2.axvline(35.0, color="#C0392B", linestyle="--", linewidth=1.0, alpha=0.85)
    ax2.text(35.9, 12.2, "35 ms P90 UAV Deadline", color="#C0392B", fontsize=6.5, rotation=90, va="bottom", ha="left")
    ax2.axvspan(6.0, 35.0, color="#EAFAF1", alpha=0.35, zorder=1)
    ax2.set_xlim(6, 76)
    ax2.set_ylim(11.5, 36.2)
    ax2.set_xlabel("CUDA Graph FP16 P90 End-to-End Latency (ms)")
    ax2.set_ylabel(f"Iso-FP Tiny Recall @ {ref_fp:.2f} FP/img (%)")
    ax2.set_title("(b) Frozen VisDrone-test-dev (1,610 Unseen Imgs)")
    ax2.grid(alpha=0.28, linestyle="--")

    fig.tight_layout(w_pad=1.4)
    save_both(fig, "fig1_teaser_diagnosis_and_pareto")


def gen_fig2_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    ax.set_xlim(0, 140)
    ax.set_ylim(0, 56)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.35,rounding_size=1.1",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.0,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - 1.5, title, ha="center", va="top", fontsize=6.3, fontweight="bold", color=ec)
        ax.plot([x + 1.2, x + w - 1.2], [y + h - 5.0, y + h - 5.0], color=ec, linewidth=0.45, alpha=0.5)
        ax.text(x + 1.4, y + h - 6.3, body, ha="left", va="top", fontsize=5.25, color="#1C2833", linespacing=1.26)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#34495E") -> None:
        arr = FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>,head_length=3.5,head_width=2.2",
            linewidth=0.95,
            color=color,
        )
        ax.add_patch(arr)

    # Input
    box(
        0.8,
        18.0,
        16.5,
        24.0,
        "UAV Frame",
        "1.3K-4K RGB\n(H x W x 3)\n\nFixed Budget:\nK = 4 Windows\n(320 or 640 px)",
        "#F8F9F9",
        "#2C3E50",
    )

    # Stage 1
    box(
        20.5,
        33.2,
        31.5,
        21.0,
        "Stage 1: Scout (2.39 ms CG)",
        "- YOLO26n @ 512 (FP16 Graph)\n- Base B_0 (cap=300, 1.45 ms)\n- Zero-Cost P3 Hook -> P_obj\n  on content grid (0.26 ms)",
        "#EBF5FB",
        "#1F618D",
    )

    # Stage 2
    box(
        20.5,
        8.5,
        31.5,
        20.5,
        "Stage 2: P3 Cluster Selector",
        "- Reliable Mask (>=0.375, >=24px)\n- Prior M = P_obj^gamma*(1-R_m)\n- Integral Submodular K=4\n- 0.44 ms CPU | 87.0-87.9% Cov.",
        "#E8F8F5",
        "#117864",
    )

    # Stage 3
    box(
        55.5,
        11.0,
        39.2,
        40.0,
        "Stage 3: 2x2 Packing & Sniper-NWD",
        "2x2 Mosaic + 32px Gray Gutter:\n- pack672 (1.0x native, 7.86 GFLOPs)\n- pack960 (1.45x zoom, 14.38 GFLOPs)\n\nDecoupled Sniper-NWD (Single Replay):\n- Decoupled neg. denominator fix\n- Border-cut <50% -> IGNORE_CLASS\n- Pixel-space NWD (C=12.8) + CIoU\n- GPU Fwd: 3.74 ms (672) / 5.48 ms (960)",
        "#FEF9E7",
        "#9A7D0A",
    )

    # Stage 4
    box(
        98.0,
        11.0,
        41.2,
        40.0,
        "Stage 4: Post-Unpack Fusion",
        "Gutter Filter + Cut Distance d_cut:\n\n[Real-Time Safety] CTCF (1.1 ms):\n1. Ghost replace (protect >=0.25)\n2. 12px internal cut-edge taper\n3. IOS>=0.6 & regular scale gate\n4. Budget calibration (lost = 0)\n-> P90: 23.0 ms (RB7) / 26.6 ms (RB8)\n\n[Plug-In]: NMS (Iso-FP) | SCAHI (AP)",
        "#EAFAF1",
        "#1E8449",
    )

    # Bottom training callout bar
    patch_bar = FancyBboxPatch(
        (0.8, 1.0),
        138.4,
        5.5,
        boxstyle="round,pad=0.25,rounding_size=0.9",
        facecolor="#F4ECF7",
        edgecolor="#6C3483",
        linewidth=0.85,
    )
    ax.add_patch(patch_bar)
    ax.text(
        70.0,
        3.75,
        "Zero-Leakage Protocol: Scene-Disjoint Train Pool -> clean_100 Calibration (0-Overlap) -> Frozen VisDrone-test-dev (1,610 Imgs) & Zero-Shot DOTA 2K-4K",
        ha="center",
        va="center",
        fontsize=5.45,
        fontweight="bold",
        color="#4A235A",
    )

    arrow(17.5, 35.0, 20.3, 41.5)
    arrow(36.2, 33.0, 36.2, 29.2, "#117864")
    arrow(17.5, 31.1, 55.3, 31.1, "#7F8C8D")
    arrow(52.2, 18.8, 55.3, 21.5, "#117864")
    arrow(52.2, 46.5, 97.8, 46.5, "#1F618D")
    arrow(94.9, 31.1, 97.8, 31.1, "#9A7D0A")

    save_both(fig, "fig2_map_yolo_architecture")


def gen_fig3_selector_and_cudagraph() -> None:
    dota = {r["method"]: r for r in read_csv(ROOT / "runs/route_b/cross_dataset_dota/dota_2k4k_summary.csv")}
    eager = {
        (r["precision"], r["method"]): r for r in read_csv(ROOT / "runs/route_b/final/paired_timing.csv")
    }
    cg = {
        (r["precision"], r["method"]): r for r in read_csv(ROOT / "runs/route_b/final/cudagraph_timing.csv")
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.65))

    # (a) Missed-tiny window coverage on VisDrone official_val & Zero-shot DOTA 2K-4K
    cats = [
        "SAHI-4\n(VisDr.)",
        "Res-Peak\n(VisDr.)",
        "P3-Clust\n(VisDr.)",
        "Hybrid\n(VisDr.)",
        "SAHI-4\n(DOTA)",
        "P3 K=4\n(DOTA)",
        "P3 K=8\n(DOTA)",
    ]
    covs = [
        39.74,
        65.32,
        87.02,
        87.86,
        100.0 * float(dota["SAHI_grid4_pack672_T0"]["missed_tiny_coverage"]),
        100.0 * float(dota["RB8_crop640_K4_pack960_SniperNWD"]["missed_tiny_coverage"]),
        100.0 * float(dota["RB8_crop640_K8_2xpack960_SniperNWD"]["missed_tiny_coverage"]),
    ]
    bar_colors = ["#95A5A6", "#F39C12", "#1F618D", "#154360", "#BDC3C7", "#1B9E77", "#117864"]
    x1 = np.arange(len(cats))
    b1 = ax1.bar(x1, covs, width=0.62, color=bar_colors, edgecolor="#2C3E50", linewidth=0.5, zorder=3)
    for bx, v in zip(b1, covs):
        ax1.text(
            bx.get_x() + bx.get_width() / 2,
            v + 1.6,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold" if v > 67 else "normal",
        )
    ax1.axvline(3.5, color="#7F8C8D", linestyle=":", linewidth=0.9)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(cats, fontsize=5.85)
    ax1.set_ylim(0, 103)
    ax1.set_ylabel("Missed-Tiny Coverage (%)")
    ax1.set_title("(a) Zero-Cost P3 Submodular Coverage")
    ax1.grid(axis="y", alpha=0.28, linestyle="--")

    # (b) Eager FP16 vs CUDA Graph FP16 Paired Latency
    methods = [
        ("B0_T0_640@512", "Full-512"),
        ("B1_T0_640@640", "Full-640"),
        ("B2_T0_640@1280", "Full-1280"),
        ("RB7_p3_cluster_pack672_SniperNWD", "RB7\n(pack672)"),
        ("RB8_p3_cluster_pack960_SniperNWD", "RB8\n(pack960)"),
        ("seq_4x640", "Seq\n4x640"),
    ]
    x2 = np.arange(len(methods))
    w = 0.36
    v_eager = [float(eager[("FP16", m)]["median_ms"]) for m, _ in methods]
    v_cg = [float(cg[("FP16", m)]["median_ms"]) for m, _ in methods]

    b_e = ax2.bar(x2 - w / 2, v_eager, width=w, color="#AEB6BF", edgecolor="#2C3E50", linewidth=0.5, label="Eager PyTorch FP16", zorder=3)
    b_c = ax2.bar(x2 + w / 2, v_cg, width=w, color="#1B9E77", edgecolor="#2C3E50", linewidth=0.5, label="CUDA Graph FP16 (0.00 diff)", zorder=3)
    for bx, v in zip(b_c, v_cg):
        ax2.text(bx.get_x() + bx.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold", color="#0E6251")
    for bx, v in zip(b_e, v_eager):
        ax2.text(bx.get_x() + bx.get_width() / 2, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.1, color="#566573")

    ax2.axhline(35.0, color="#C0392B", linestyle="--", linewidth=0.9, label="35 ms Real-Time Budget")
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl for _, lbl in methods], fontsize=6.6)
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("End-to-End Median Latency (ms)")
    ax2.set_title("(b) Eliminating Kernel-Launch Floor")
    ax2.legend(loc="upper left", frameon=True)
    ax2.grid(axis="y", alpha=0.28, linestyle="--")

    fig.tight_layout(w_pad=1.4)
    save_both(fig, "fig3_selector_coverage_and_cudagraph")


def gen_fig4_controlled_factorial() -> None:
    val = {r["method"]: r for r in read_csv(ROOT / "runs/route_b/final/controlled_fusion_val.csv")}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.75), gridspec_kw={"width_ratios": [1.14, 0.96]})

    # (a) 2x2x5 Same-Weight Same-Window Tiny AP50:95
    groups = [
        ("G1_T0_p3_pack960", "G1: T0_640\nP3-pack960\n(4 win, 14.4G)"),
        ("G2_Sniper_p3_pack960", "G2: SniperNWD\nP3-pack960\n(4 win, 14.4G)"),
        ("G3_T0_sahi640", "G3: T0_640\nSAHI-640\n(5.2 win, 29.5G)"),
        ("G4_Sniper_sahi640", "G4: SniperNWD\nSAHI-640\n(5.2 win, 29.5G)"),
    ]
    fusions = [
        ("NMS", "NMS", "#5D6D7E"),
        ("WBF", "WBF", "#E67E22"),
        ("SCAHI_f5", "SCAHI (f=5)", "#5499C7"),
        ("SCAHI_f13", "SCAHI (f=13)", "#1F618D"),
        ("CTCF", "CTCF (lost=0)", "#1B9E77"),
    ]
    x = np.arange(len(groups))
    w = 0.155
    for idx, (fk, flbl, col) in enumerate(fusions):
        off = (idx - 2.0) * w
        ys = [100.0 * float(val[f"{gp}_{fk}"]["tiny_ap50_95"]) for gp, _ in groups]
        bars = ax1.bar(x + off, ys, width=w * 0.92, color=col, label=flbl, zorder=3)
        for bx, yv in zip(bars, ys):
            if yv >= 12.65:
                ax1.text(bx.get_x() + bx.get_width() / 2, yv + 0.15, f"{yv:.2f}", ha="center", va="bottom", fontsize=6.5, fontweight="bold", color="#154360")

    b2_640 = 100.0 * float(val["B2_T0_640@1280"]["tiny_ap50_95"])
    b2_1280 = 100.0 * float(val["B2_T0_1280@1280"]["tiny_ap50_95"])
    ax1.axhline(b2_640, color="#566573", linestyle=":", linewidth=1.0, label=f"Full-1280 (T0_640): {b2_640:.2f}%")
    ax1.axhline(b2_1280, color="#C0392B", linestyle="--", linewidth=1.1, label=f"Full-1280 (T0_1280): {b2_1280:.2f}%")
    ax1.set_xticks(x)
    ax1.set_xticklabels([gl for _, gl in groups], fontsize=6.4)
    ax1.set_ylim(7.5, 15.15)
    ax1.set_ylabel("Tiny AP50:95 (%)")
    ax1.set_title("(a) Controlled 2x2x5 Fusion & Training Isolation")
    ax1.legend(loc="upper center", ncol=3, fontsize=5.65, frameon=True)
    ax1.grid(axis="y", alpha=0.28, linestyle="--")

    # (b) Iso-FP Tiny Recall Curves across FP budgets
    budgets = [
        ("tiny_recall_at_tiny_fp_5.0", 5.0),
        ("tiny_recall_at_tiny_fp_ref", float(val["B2_T0_1280@1280"]["ref_tiny_fp_per_image"])),
        ("tiny_recall_at_tiny_fp_10.0", 10.0),
        ("tiny_recall_at_tiny_fp_15.0", 15.0),
    ]
    xs = [b[1] for b in budgets]
    curves = [
        ("G2_Sniper_p3_pack960_NMS", "G2: P3-pack960 + NMS", "-o", "#1F618D", 1.5),
        ("B2_T0_1280@1280", "Full-1280 (T0_1280)", "--s", "#C0392B", 1.4),
        ("G2_Sniper_p3_pack960_WBF", "G2: P3-pack960 + WBF", "-^", "#E67E22", 1.15),
        ("G4_Sniper_sahi640_NMS", "G4: SAHI-640 + NMS", ":d", "#8E44AD", 1.15),
        ("B2_T0_640@1280", "Full-1280 (T0_640)", ":s", "#566573", 1.1),
        ("G2_Sniper_p3_pack960_CTCF", "G2: P3-pack960 + CTCF", "-v", "#1B9E77", 1.25),
        ("G1_T0_p3_pack960_NMS", "G1: T0_640 + NMS", "-.o", "#95A5A6", 1.0),
    ]
    for key, lbl, style, col, lw in curves:
        ys = [100.0 * float(val[key][col_k]) for col_k, _ in budgets]
        ax2.plot(xs, ys, style, color=col, linewidth=lw, markersize=3.8, label=lbl)

    ax2.axvline(xs[1], color="#C0392B", alpha=0.25, linestyle="--", linewidth=0.9)
    ax2.set_xlabel("Matched Tiny False-Positive Budget (Tiny FP / image)")
    ax2.set_ylabel("Iso-FP Tiny Recall (%)")
    ax2.set_title("(b) Iso-FP Tiny Recall Curves (official_val)")
    ax2.legend(loc="lower right", fontsize=5.95, frameon=True)
    ax2.grid(alpha=0.28, linestyle="--")

    fig.tight_layout(w_pad=1.3)
    save_both(fig, "fig4_controlled_2x2x5_factorial")


def gen_fig5_qualitative_testdev() -> None:
    from collections import defaultdict
    import torch
    from ultralytics.utils.nms import non_max_suppression
    from ultralytics.utils.ops import scale_boxes

    manifest = json.loads((ROOT / "data/visdrone/official_test_dev.json").read_text(encoding="utf-8"))
    tiny_by_img: dict[int, int] = defaultdict(int)
    for ann in manifest["annotations"]:
        if ann.get("category_id", 0) in range(1, 11) and max(ann["bbox"][2], ann["bbox"][3]) <= 32.0:
            tiny_by_img[int(ann["image_id"])] += 1

    best_rec = None
    best_tiny = -1
    for rec in manifest["images"]:
        cnt = tiny_by_img[int(rec["id"])]
        if 55 <= cnt <= 95 and rec["width"] >= 1360 and cnt > best_tiny:
            best_tiny = cnt
            best_rec = rec
    assert best_rec is not None

    img_root = Path(manifest["image_root"])
    img_path = img_root / best_rec["file_name"]
    bgr = cv2.imread(str(img_path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    frozen = json.loads((ROOT / "runs/route_b/final/frozen-route-b-final.json").read_text(encoding="utf-8"))
    settings = frozen["settings"]
    scout = Stage1Detector(ROOT / settings["weights"]["T0_640"], 512, "cuda:0", half=False, e2e=False)
    sniper = Stage1Detector(Path(settings["weights"]["SniperNWD"]), 960, "cuda:0", half=False, e2e=False)

    prep = scout.prepare(bgr)
    with torch.inference_mode():
        raw = scout.raw(prep)
        probs, geom = extract_p3_probs(raw, prep, nc=scout.nc)
        dets = non_max_suppression(raw.float(), 0.001, 0.7, max_det=1000, nc=scout.nc, max_time_img=1e3)[0].clone()
        dets[:, :4] = scale_boxes(prep.input_shape, dets[:, :4], prep.shape)
        rows = dets[:, :6].cpu().numpy()
    p_obj, _ = p3_heatmaps(probs, geom)

    sx, sy = effective_scales(w, h, 640)
    sizes = rows[:, 2:4] - rows[:, :2]
    area = sizes[:, 0] * sx * sizes[:, 1] * sy
    rel_mask = (area >= 24.0**2) & (rows[:, 4] >= float(settings["reliable_conf"]))
    rel_boxes = rows[rel_mask, :4]

    prior = build_prior(
        p_obj,
        reliable_boxes=rel_boxes,
        image_shape=(h, w),
        shrink=float(settings["shrink"]),
        gamma=float(settings["gamma"]),
        mask_suppress=float(settings["mask_suppress"]),
        reliable_conf=float(settings["reliable_conf"]),
    )
    windows = select_cluster_windows(
        prior,
        (h, w),
        limit=4,
        side=320,
        suppress_iou=float(settings["suppress_iou"]),
        decay_factor=float(settings["decay_factor"]),
        grid_stride=int(settings["grid_stride"]),
    )

    canvas, layout = pack_windows_canvas(bgr, windows, tile_px=464, gutter_px=32)
    prep_c = sniper.prepare(canvas)
    with torch.inference_mode():
        raw_c = sniper.raw(prep_c)
        dets_c = non_max_suppression(raw_c.float(), 0.001, 0.7, max_det=1000, nc=sniper.nc, max_time_img=1e3)[0].clone()
        dets_c[:, :4] = scale_boxes(prep_c.input_shape, dets_c[:, :4], prep_c.shape)
        canvas_rows = dets_c[:, :6].cpu().numpy()

    local_unpacked = unpack_canvas_detections(canvas_rows, layout, gutter_tol_px=4.0)

    def _to_dicts(arr: np.ndarray) -> list[dict]:
        return [
            {"xyxy": [float(r[0]), float(r[1]), float(r[2]), float(r[3])], "confidence": float(r[4]), "class_id": int(r[5])}
            for r in arr
        ]

    base_dicts = _to_dicts(rows[:300])
    local_dicts = [lr[:150] if isinstance(lr[0], dict) else _to_dicts(np.asarray(lr)[:150]) if len(lr) else [] for lr in local_unpacked]

    f_raw = dict(settings["fusion"])
    f_raw["tau_by_budget"] = {int(k): float(v) for k, v in f_raw["tau_by_budget"].items()}
    rb8_cal = frozen.get("calibrated", frozen.get("calibrated_configs", {})).get("RB8_p3_cluster_pack960_SniperNWD", {})
    if "temperature" in rb8_cal:
        f_raw["temperature"] = float(rb8_cal["temperature"])
    if "tau" in rb8_cal:
        f_raw["tau_by_budget"][4] = float(rb8_cal["tau"])
    ctcf_cfg = FusionConfig(**f_raw)
    fused_res = fuse_ctcf(base_dicts, local_dicts, windows, (h, w), budget=4, config=ctcf_cfg)
    fused_dicts = fused_res[0] if isinstance(fused_res, tuple) else fused_res

    scout_work = [b for b in base_dicts if float(b["confidence"]) >= 0.25]
    fused_work = [b for b in fused_dicts if float(b["confidence"]) >= 0.25]

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35), gridspec_kw={"width_ratios": [1.22, 0.92, 1.05]})

    # Panel (a): Scout @ 512 + P3 Semantic Prior Heatmap + Selected K=4 Windows
    prior_up = cv2.resize(prior, (w, h), interpolation=cv2.INTER_LINEAR)
    heat_u8 = np.clip(prior_up / (prior_up.max() + 1e-6) * 255.0, 0, 255).astype(np.uint8)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blend = cv2.addWeighted(rgb, 0.62, heat_rgb, 0.38, 0)
    axes[0].imshow(blend)
    for idx, (wx1, wy1, wx2, wy2) in enumerate(windows):
        axes[0].add_patch(Rectangle((wx1, wy1), wx2 - wx1, wy2 - wy1, fill=False, edgecolor="#00FFCC", linewidth=1.25))
        axes[0].text(
            wx1 + 10,
            wy1 + 42,
            f"W{idx+1}",
            color="#00FFCC",
            fontsize=6.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.12", "fc": "#0B5345", "ec": "none", "alpha": 0.8},
        )
    axes[0].set_title(f"(a) P3 Prior & K=4 Windows ({best_rec['file_name'][:11]})", fontsize=7.3)
    axes[0].axis("off")

    # Panel (b): 2x2 Mosaic Canvas with 32px Gray Gutter + Sniper-NWD boxes
    canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    axes[1].imshow(canvas_rgb)
    for r in canvas_rows:
        if float(r[4]) >= 0.25:
            axes[1].add_patch(Rectangle((r[0], r[1]), r[2] - r[0], r[3] - r[1], fill=False, edgecolor="#2ECC71", linewidth=0.72))
    axes[1].set_title("(b) 2x2 Gutter Canvas (pack960)", fontsize=7.3)
    axes[1].axis("off")

    # Panel (c): Pick window with most recovered tiny boxes for zoom-in
    best_w = windows[0]
    best_gain = -1
    for cand_w in windows:
        cx1, cy1, cx2, cy2 = cand_w
        s_cnt = sum(1 for b in scout_work if cx1 <= (b["xyxy"][0] + b["xyxy"][2]) / 2 <= cx2 and cy1 <= (b["xyxy"][1] + b["xyxy"][3]) / 2 <= cy2)
        f_cnt = sum(1 for b in fused_work if cx1 <= (b["xyxy"][0] + b["xyxy"][2]) / 2 <= cx2 and cy1 <= (b["xyxy"][1] + b["xyxy"][3]) / 2 <= cy2)
        if f_cnt - s_cnt > best_gain:
            best_gain = f_cnt - s_cnt
            best_w = cand_w

    zx1, zy1, zx2, zy2 = (int(v) for v in best_w)
    crop_rgb = rgb[zy1:zy2, zx1:zx2].copy()
    axes[2].imshow(crop_rgb)

    def _in_roi(b: dict) -> bool:
        bx1, by1, bx2, by2 = b["xyxy"]
        cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    scout_roi = [b for b in scout_work if _in_roi(b)]
    fused_roi = [b for b in fused_work if _in_roi(b)]
    rec_count = 0
    for b in fused_roi:
        bx1, by1, bx2, by2 = b["xyxy"]
        bw, bh = bx2 - bx1, by2 - by1
        is_base = False
        for sb in scout_roi:
            sx1, sy1, sx2, sy2 = sb["xyxy"]
            ix1, iy1 = max(bx1, sx1), max(by1, sy1)
            ix2, iy2 = min(bx2, sx2), min(by2, sy2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            union = bw * bh + (sx2 - sx1) * (sy2 - sy1) - inter + 1e-6
            if inter / union >= 0.45:
                is_base = True
                break
        if not is_base:
            rec_count += 1
        col = "#F39C12" if is_base else "#00FF66"
        lw = 0.95 if is_base else 1.25
        axes[2].add_patch(Rectangle((bx1 - zx1, by1 - zy1), bw, bh, fill=False, edgecolor=col, linewidth=lw))

    axes[2].set_title(f"(c) Zoom: {len(scout_roi)} Scout (orange) + {rec_count} Recovered (green)", fontsize=7.0)
    axes[2].axis("off")

    fig.tight_layout(w_pad=0.6)
    save_both(fig, "fig5_qualitative_testdev")


def gen_fig6_dota_cross_dataset() -> None:
    dota = {r["method"]: r for r in read_csv(ROOT / "runs/route_b/cross_dataset_dota/dota_2k4k_summary.csv")}
    fig, ax = plt.subplots(figsize=(3.50, 2.45))

    pts = [
        ("Full_640", "Full-640", "s", "#566573", (5, 2)),
        ("SAHI_grid4_pack672_T0", "SAHI-grid4 (K=4)", "^", "#95A5A6", (5, -8)),
        ("RB7_K4_pack672_SniperNWD", "RB7 (320, K=4)", "o", "#48C9B0", (5, -4)),
        ("RB8_crop640_K4_pack960_SniperNWD", "RB8 (640, K=4)\n67.4% cov.", "o", "#1B9E77", (5, -14)),
        ("RB8_crop640_K8_2xpack960_SniperNWD", "RB8 (640, K=8)\n89.2% cov., 4x less FLOPs", "o", "#117864", (4, -18)),
        ("Full_1280", "Full-1280", "s", "#34495E", (5, 2)),
        ("SAHI_full_640_NMS", "SAHI-full-640\n(19.4 tiles)", "^", "#D35400", (-66, -15)),
    ]
    for key, lbl, mk, col, (dx, dy) in pts:
        gx = float(dota[key]["gflops"])
        ay = 100.0 * float(dota[key]["tiny_ap50"])
        ax.scatter(gx, ay, s=38, marker=mk, color=col, zorder=4)
        ax.annotate(
            lbl,
            (gx, ay),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=6.1,
            color=col,
            fontweight="bold" if "RB8 (640" in lbl else "normal",
        )

    ax.set_xlim(0, 118)
    ax.set_ylim(4, 49)
    ax.set_xlabel("Total Compute per Frame (GFLOPs)")
    ax.set_ylabel("Zero-Shot Tiny Vehicle AP50 (%)")
    ax.set_title("Zero-Shot Transfer on DOTA-v1.0 (2K-4K Satellite)")
    ax.grid(alpha=0.28, linestyle="--")

    fig.tight_layout()
    save_both(fig, "fig6_dota_cross_dataset")


def main() -> None:
    gen_fig1_teaser()
    gen_fig2_architecture()
    gen_fig3_selector_and_cudagraph()
    gen_fig4_controlled_factorial()
    gen_fig5_qualitative_testdev()
    gen_fig6_dota_cross_dataset()


if __name__ == "__main__":
    main()
