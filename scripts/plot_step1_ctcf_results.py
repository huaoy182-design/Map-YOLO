from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


STAGE_ORDER = ("M0_legacy", "M1_upgrade", "M2_trunc_scale", "M3_ctcf_full")
STAGE_LABELS = {
    "M0_legacy": "M0 Legacy",
    "M1_upgrade": "M1 Upgrade",
    "M2_trunc_scale": "M2 Trunc+Scale",
    "M3_ctcf_full": "M3 CTCF Full",
}
STAGE_COLORS = {
    "M0_legacy": "#7F8C8D",
    "M1_upgrade": "#E67E22",
    "M2_trunc_scale": "#2980B9",
    "M3_ctcf_full": "#1B9E77",
}

LADDER_METHODS = ("C-2", "C-4", "C-8", "A1-4", "A1-8")
C_BUDGET_METHODS = ("C-2", "C-4", "C-8")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.8,
            "ytick.labelsize": 8.8,
            "legend.fontsize": 8.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.35,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def load_csv_rows(csv_path: Path) -> list[dict[str, str]]:
    with Path(csv_path).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index_detection_rows(
    rows: Iterable[dict[str, str]],
) -> tuple[dict[str, str], dict[tuple[str, str], dict[str, str]]]:
    baseline_row: dict[str, str] | None = None
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        stage = row["stage"].strip()
        method = row["method"].strip()
        if stage == "baseline" or method == "base-0":
            baseline_row = row
        else:
            indexed[(stage, method)] = row
    if baseline_row is None:
        raise ValueError("Missing baseline (base-0) row in detection CSV.")
    return baseline_row, indexed


def _index_waterfall_rows(
    rows: Iterable[dict[str, str]], split: str = "official_val"
) -> dict[str, dict[str, str]]:
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        if row["split"].strip() == split:
            indexed[row["budget"].strip()] = row
    if not indexed:
        raise ValueError(f"No rows found for split='{split}' in waterfall CSV.")
    return indexed


def plot_ctcf_ladder(
    detection_rows: list[dict[str, str]],
    output_path: Path,
    dpi: int = 220,
) -> Path:
    _configure_style()
    baseline_row, indexed = _index_detection_rows(detection_rows)

    methods = [m for m in LADDER_METHODS if any((s, m) in indexed for s in STAGE_ORDER)]
    if not methods:
        raise ValueError("No matching budget methods found for CTCF ladder plot.")

    base_tiny = float(baseline_row["tiny_ap50_95"]) * 100.0
    base_reg = float(baseline_row["regular_ap50_95"]) * 100.0

    x = np.arange(len(methods), dtype=float)
    bar_w = 0.19
    offsets = np.linspace(-1.5 * bar_w, 1.5 * bar_w, len(STAGE_ORDER))

    fig, (ax_tiny, ax_reg) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=dpi)

    # Left panel: Tiny AP50:95 (%)
    tiny_max = base_tiny
    for idx, stage in enumerate(STAGE_ORDER):
        vals = [float(indexed[(stage, m)]["tiny_ap50_95"]) * 100.0 for m in methods]
        tiny_max = max(tiny_max, max(vals))
        bars = ax_tiny.bar(
            x + offsets[idx],
            vals,
            width=bar_w,
            color=STAGE_COLORS[stage],
            edgecolor="white",
            linewidth=0.5,
            label=STAGE_LABELS[stage],
            zorder=3,
        )
        if stage in ("M0_legacy", "M3_ctcf_full"):
            dx = -0.05 if stage == "M0_legacy" else 0.03
            for b, v in zip(bars, vals):
                ax_tiny.text(
                    b.get_x() + b.get_width() / 2.0 + dx,
                    v + 0.06,
                    f"{v:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    color="#222222",
                    fontweight="bold" if stage == "M3_ctcf_full" else "normal",
                )

    ax_tiny.axhline(
        base_tiny,
        color="#2C3E50",
        linestyle="--",
        linewidth=1.2,
        label="base-0 (Tiny 1.92% | Reg 19.02%)",
        zorder=4,
    )

    # Highlight C-8 and A1-4 exact progression callouts
    for target_m, tx_dx in (("C-8", -0.25), ("A1-4", 0.12)):
        if target_m in methods and ("M0_legacy", target_m) in indexed and ("M3_ctcf_full", target_m) in indexed:
            m_idx = methods.index(target_m)
            v0 = float(indexed[("M0_legacy", target_m)]["tiny_ap50_95"]) * 100.0
            v3 = float(indexed[("M3_ctcf_full", target_m)]["tiny_ap50_95"]) * 100.0
            ax_tiny.annotate(
                f"{target_m}: {v0:.2f}% \u2192 {v3:.2f}%",
                xy=(x[m_idx] + offsets[3], v3 + 0.27),
                xytext=(x[m_idx] + tx_dx, v3 + 0.62),
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color="#145A32",
                arrowprops=dict(arrowstyle="->", color="#145A32", lw=0.9),
                bbox=dict(boxstyle="round,pad=0.2", fc="#EAFAF1", ec="#1B9E77", lw=0.7),
                zorder=5,
            )

    if "C-8" in methods and "A1-4" in methods:
        sep_x = (methods.index("C-8") + methods.index("A1-4")) / 2.0
        ax_tiny.axvline(sep_x, color="#BDC3C7", linestyle=":", linewidth=1.0, zorder=2)

    ax_tiny.set_title("(a) Tiny-Object AP50:95 (%) on official_val")
    ax_tiny.set_ylabel("Tiny AP50:95 (%)")
    ax_tiny.set_xticks(x)
    ax_tiny.set_xticklabels(methods)
    ax_tiny.set_ylim(0.0, tiny_max + 1.15)
    ax_tiny.yaxis.grid(True, zorder=0)

    # Right panel: Regular AP50:95 (>=24 px, %)
    reg_vals_all = [base_reg]
    for idx, stage in enumerate(STAGE_ORDER):
        vals = [float(indexed[(stage, m)]["regular_ap50_95"]) * 100.0 for m in methods]
        reg_vals_all.extend(vals)
        bars = ax_reg.bar(
            x + offsets[idx],
            vals,
            width=bar_w,
            color=STAGE_COLORS[stage],
            edgecolor="white",
            linewidth=0.5,
            label=STAGE_LABELS[stage],
            zorder=3,
        )
        if stage in ("M0_legacy", "M3_ctcf_full"):
            dx = -0.05 if stage == "M0_legacy" else 0.03
            for b, v in zip(bars, vals):
                ax_reg.text(
                    b.get_x() + b.get_width() / 2.0 + dx,
                    v + 0.06,
                    f"{v:.2f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    color="#222222",
                    fontweight="bold" if stage == "M3_ctcf_full" else "normal",
                )

    ax_reg.axhline(
        base_reg,
        color="#2C3E50",
        linestyle="--",
        linewidth=1.2,
        label=f"base-0 ({base_reg:.2f}%)",
        zorder=4,
    )

    if "C-8" in methods and "A1-4" in methods:
        sep_x = (methods.index("C-8") + methods.index("A1-4")) / 2.0
        ax_reg.axvline(sep_x, color="#BDC3C7", linestyle=":", linewidth=1.0, zorder=2)

    ax_reg.set_title("(b) Regular AP50:95 (\u226524 px, %) on official_val")
    ax_reg.set_ylabel("Regular AP50:95 (%)")
    ax_reg.set_xticks(x)
    ax_reg.set_xticklabels(methods)
    ax_reg.set_ylim(min(reg_vals_all) - 0.8, max(reg_vals_all) + 0.75)
    ax_reg.yaxis.grid(True, zorder=0)

    handles, labels = ax_tiny.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        "CTCF Ablation Ladder on official_val (548 Images)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.94))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def plot_recovered_and_fp(
    detection_rows: list[dict[str, str]],
    waterfall_rows: list[dict[str, str]],
    output_path: Path,
    dpi: int = 220,
) -> Path:
    _configure_style()
    baseline_row, indexed = _index_detection_rows(detection_rows)
    wf_indexed = _index_waterfall_rows(waterfall_rows, split="official_val")

    budgets = [b for b in C_BUDGET_METHODS if b in wf_indexed]
    if not budgets:
        raise ValueError("No C-2/C-4/C-8 budgets found in waterfall CSV.")

    x = np.arange(len(budgets), dtype=float)

    # Left panel: Four-Stage Tiny-Object Recovery Funnel
    funnel_series = [
        (
            "S3b Raw Crop Work-Conf Recognized",
            [int(wf_indexed[b]["s3b_crop_work_recognized"]) for b in budgets],
            "#5D6D7E",
        ),
        (
            "S4 Legacy Fused (M0)",
            [int(wf_indexed[b]["s4_legacy_fused_recovered"]) for b in budgets],
            STAGE_COLORS["M0_legacy"],
        ),
        (
            "S4 M1 Upgrade (Ghost-Suicide Fixed)",
            [int(indexed[("M1_upgrade", b)]["recovered"]) for b in budgets],
            STAGE_COLORS["M1_upgrade"],
        ),
        (
            "S4 M3 Full CTCF",
            [int(indexed[("M3_ctcf_full", b)]["recovered"]) for b in budgets],
            STAGE_COLORS["M3_ctcf_full"],
        ),
    ]

    fig, (ax_rec, ax_fp) = plt.subplots(1, 2, figsize=(11.6, 4.4), dpi=dpi)

    bar_w_rec = 0.19
    offsets_rec = np.linspace(-1.5 * bar_w_rec, 1.5 * bar_w_rec, len(funnel_series))
    rec_max = 0
    for idx, (label, vals, color) in enumerate(funnel_series):
        rec_max = max(rec_max, max(vals))
        bars = ax_rec.bar(
            x + offsets_rec[idx],
            vals,
            width=bar_w_rec,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            label=label,
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax_rec.text(
                b.get_x() + b.get_width() / 2.0,
                v + 45,
                f"{v}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax_rec.set_title("(a) Four-Stage Tiny-Object Recovery Funnel")
    ax_rec.set_ylabel("Recovered Tiny Ground-Truth Objects")
    ax_rec.set_xticks(x)
    ax_rec.set_xticklabels(budgets)
    ax_rec.set_ylim(0, rec_max * 1.16)
    ax_rec.yaxis.grid(True, zorder=0)
    ax_rec.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#E5E7E9")

    # Right panel: All-Scale False Positives per Image
    base_fp = float(baseline_row["all_fp_per_image"])
    bar_w_fp = 0.19
    offsets_fp = np.linspace(-1.5 * bar_w_fp, 1.5 * bar_w_fp, len(STAGE_ORDER))
    fp_max = base_fp
    for idx, stage in enumerate(STAGE_ORDER):
        vals = [float(indexed[(stage, b)]["all_fp_per_image"]) for b in budgets]
        fp_max = max(fp_max, max(vals))
        bars = ax_fp.bar(
            x + offsets_fp[idx],
            vals,
            width=bar_w_fp,
            color=STAGE_COLORS[stage],
            edgecolor="white",
            linewidth=0.5,
            label=STAGE_LABELS[stage],
            zorder=3,
        )
        for b, v in zip(bars, vals):
            ax_fp.text(
                b.get_x() + b.get_width() / 2.0,
                v + 0.55,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#222222",
            )

    ax_fp.axhline(
        base_fp,
        color="#2C3E50",
        linestyle="--",
        linewidth=1.2,
        label=f"base-0 ({base_fp:.2f} FP/img)",
        zorder=4,
    )

    ax_fp.set_title("(b) All-Scale False Positives per Image")
    ax_fp.set_ylabel("All-Scale False Positives / Image")
    ax_fp.set_xticks(x)
    ax_fp.set_xticklabels(budgets)
    ax_fp.set_ylim(0.0, fp_max * 1.16)
    ax_fp.yaxis.grid(True, zorder=0)
    ax_fp.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#E5E7E9")

    fig.suptitle(
        "Tiny-Object Recovery Funnel & False-Positive Control on official_val (C-2, C-4, C-8)",
        fontsize=11.3,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=dpi)
    plt.close(fig)
    return output_path


def generate_all_figures(
    detection_csv: Path,
    waterfall_csv: Path,
    output_dir: Path,
    dpi: int = 220,
) -> tuple[Path, Path]:
    detection_rows = load_csv_rows(detection_csv)
    waterfall_rows = load_csv_rows(waterfall_csv)
    fig1 = plot_ctcf_ladder(
        detection_rows,
        Path(output_dir) / "ctcf_ladder_official_val.png",
        dpi=dpi,
    )
    fig2 = plot_recovered_and_fp(
        detection_rows,
        waterfall_rows,
        Path(output_dir) / "ctcf_vs_legacy_recovered_and_fp.png",
        dpi=dpi,
    )
    return fig1, fig2


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Step 1 CTCF ablation figures.")
    parser.add_argument(
        "--detection-csv",
        type=Path,
        default=Path("runs/step1_ctcf/detection-official_val-ctcf.csv"),
    )
    parser.add_argument(
        "--waterfall-csv",
        type=Path,
        default=Path("runs/step1_ctcf/waterfall/waterfall_table.csv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/step1_ctcf/figures"),
    )
    parser.add_argument("--dpi", type=int, default=220)
    args = parser.parse_args()

    fig1, fig2 = generate_all_figures(
        detection_csv=args.detection_csv,
        waterfall_csv=args.waterfall_csv,
        output_dir=args.output_dir,
        dpi=args.dpi,
    )
    print(f"Saved: {fig1}")
    print(f"Saved: {fig2}")


if __name__ == "__main__":
    main()
