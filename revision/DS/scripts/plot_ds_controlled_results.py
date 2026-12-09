"""Plot the seed-42 controlled DS comparisons from the saved CSV exports."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

DS = Path(__file__).resolve().parents[1]
RESULTS = DS / "results"
EVAL = RESULTS / "controlled_eval"
SPLITS = ("official_val", "test-dev")
METRICS = ("tiny_ap50_95", "tiny_recall_at_tiny_fp_ref")
DENSE = (
    ("dense_992_static", "Dense_992_static", "Dense 992", "#9a4f0a", "s"),
    ("dense_1024_static", "Dense_1024_static", "Dense 1024", "#855084", "D"),
    ("dense_1280_static", "Dense_1280_static", "Dense 1280", "#444444", "^"),
)
ABLATIONS = ("ds_rank", "ds_binary", "ds_count_bce", "ds_nodisjoint")
RANK = "#007489"


def records(method: str, checkpoint: str) -> dict[tuple[str, str], dict]:
    with (EVAL / f"eval_{method}_e35_s42_{checkpoint}.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        return {(row["split"], row["budget"]): row for row in csv.DictReader(stream)}


def value(rows: dict, split: str, budget: str, metric: str) -> float:
    return 100 * float(rows[split, budget][metric])


def make_figure() -> plt.Figure:
    with (RESULTS / "equal_compute_screen" / "resource_and_timing_screen.csv").open(
        newline="", encoding="utf-8-sig"
    ) as stream:
        compute = {row["method"]: float(row["counted_gflops"]) for row in csv.DictReader(stream)}
    dense = [records(method, "last") for method, *_ in DENSE]
    ablations = [records(method, "last") for method in ABLATIONS]
    rank = ablations[0]
    budgets = ("4", "5", "6", "8")
    rank_flops = [compute[f"DS_Rank_M{budget}"] for budget in budgets]
    convergence = [records("dense_1280_static", checkpoint) for checkpoint in ("e15", "e25", "last")]
    y_limits = ((9.2, 14.6), (33.7, 44.2), (6.65, 9.7), (26.8, 34.4))
    settings = {
        "font.family": "DejaVu Sans", "font.size": 7.2, "axes.labelsize": 7.4,
        "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "pdf.fonttype": 42, "savefig.facecolor": "white",
    }
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(7.12, 5.32))
        outer = fig.add_gridspec(2, 1, left=0.089, right=0.984, top=0.836, bottom=0.119, hspace=0.39)
        fig.text(0.089, 0.96, "(a) Compute vs. accuracy", weight="bold", fontsize=9)
        fig.text(0.563, 0.96, "(b) Ablations and Dense 1280 convergence", weight="bold", fontsize=9)
        keys = [Line2D([], [], color=RANK, marker="o", label="DS-Rank", markersize=4)]
        keys.extend(
            Line2D([], [], color=color, marker=marker, linestyle="none",
                   label=f"{label} ({compute[key]:.2f})", markersize=4,
                   markerfacecolor="white")
            for _, key, label, color, marker in DENSE
        )
        fig.legend(handles=[keys[i] for i in (0, 2, 1, 3)], loc="upper left",
                   bbox_to_anchor=(0.085, 0.939), ncol=2, frameon=False,
                   fontsize=6.65, handlelength=1.15,
                   columnspacing=0.78, borderaxespad=0)
        fig.text(0.563, 0.91, "DS retrains at $M=5$  /  Dense 1280 EMA by epoch", fontsize=7)

        for split_index, split in enumerate(SPLITS):
            axes = outer[split_index].subgridspec(2, 2, hspace=0.16, wspace=0.13)
            for metric_index, metric in enumerate(METRICS):
                left = fig.add_subplot(axes[metric_index, 0])
                right = fig.add_subplot(axes[metric_index, 1], sharey=left)
                grid_row = 2 * split_index + metric_index
                for ax in (left, right):
                    ax.set_ylim(y_limits[grid_row])
                    ax.spines[["top", "right"]].set_visible(False)
                    ax.grid(axis="y", color="#dedede", linewidth=0.42)
                    ax.set_axisbelow(True)
                    ax.tick_params(length=2, pad=2)
                right.spines["left"].set_visible(False)
                right.tick_params(axis="y", left=False, labelleft=False)
                left.yaxis.set_major_locator(MultipleLocator((2, 4, 1, 3)[grid_row]))
                left.set_ylabel(("Tiny AP (%)", "Iso-FP recall (%)")[metric_index])
                left.set_xlim(6.85, 13.85)
                left.set_xticks(range(7, 14))
                y_rank = [value(rank, split, budget, metric) for budget in budgets]
                left.plot(rank_flops, y_rank, color=RANK, marker="o", markersize=3.8, linewidth=1.15)
                left.scatter(rank_flops[1], y_rank[1], facecolor="white", edgecolor=RANK,
                             linewidth=1.3, s=30, zorder=4)
                if metric_index == 0:
                    for budget, x, y in zip(budgets, rank_flops, y_rank, strict=True):
                        label = f"M=5 ({x:.2f})" if budget == "5" else f"M={budget}"
                        left.annotate(label, (x, y), xytext=(0, 7 if budget == "5" else -9),
                                      textcoords="offset points", ha="center", va="center",
                                      color=RANK, fontsize=6.5, weight="bold" if budget == "5" else "normal")
                for rows, (_, key, _, color, marker) in zip(dense, DENSE, strict=True):
                    left.plot(compute[key], value(rows, split, "", metric), marker=marker,
                              markerfacecolor="white", markeredgecolor=color,
                              markeredgewidth=1.08, markersize=4.6)

                right.set_xlim(-0.45, 7.18)
                right.set_xticks([0, 1, 2, 3, 4.65, 5.65, 6.65],
                                 ["Rank", "Binary", "Count\n+BCE", "No\nDisjoint", "E15", "E25", "E35"])
                right.axvline(3.84, color="#bfbfbf", lw=0.55, linestyle=":")
                for index, rows in enumerate(ablations):
                    right.plot(index, value(rows, split, "5", metric),
                               color=RANK if index == 0 else "#596372",
                               marker="o" if index == 0 else "s", markersize=4.2)
                if split == "official_val":
                    right.plot([4.65, 5.65, 6.65],
                               [value(rows, split, "", metric) for rows in convergence],
                               color="#444444", linestyle="--", marker="^", markersize=4.2, linewidth=1)
                else:
                    if metric_index == 0:
                        right.text(5.65, y_limits[grid_row][1] - 0.36, "E35 only",
                                   color="#555555", ha="center", fontsize=6.5)
                    right.plot(6.65, value(convergence[-1], split, "", metric),
                               color="#444444", marker="^", markersize=4.2)
                if metric_index == 0:
                    left.set_title(f"{split}  ({(7.982, 5.425)[split_index]:.3f} tiny FP/img)",
                                   loc="left", fontsize=7.4, weight="bold", pad=5)
                    for ax in (left, right):
                        ax.tick_params(axis="x", bottom=False, labelbottom=False)
                elif split_index == 1:
                    left.set_xlabel("Counted compute (GFLOPs)", labelpad=3)
        return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DS / "paper" / "figures")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig = make_figure()
    fig.savefig(args.out_dir / "fig_ds_controlled_results.pdf")
    fig.savefig(args.out_dir / "fig_ds_controlled_results.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
