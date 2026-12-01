"""读取尺度分析 JSON，绘制分桶召回率、样本数和参数集阈值对照。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter


COLORS = ("#125b83", "#ce782f", "#58746a", "#635397")
SPLIT_TITLES = {"development": "Development", "parameters": "Parameter selection"}


def _rates(rows, key):
    # NaN 会让 Matplotlib 断开曲线。空尺度桶没有可定义的召回率，不能画作零。
    return [np.nan if row[key] is None else row[key] for row in rows]


def _style_axis(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#dde3e7", linewidth=0.7)
    axis.set_axisbelow(True)


def plot_recall(reports, output, *, confidence, match_iou):
    """每列展示一个数据拆分，下面的计数与上面的召回率使用同一尺度桶。"""
    grouped = {}
    for record in reports:
        grouped.setdefault(record["split"], []).append(record)
    figure, axes = plt.subplots(
        2, len(grouped), squeeze=False, sharex="col", sharey="row",
        figsize=(6.1 * len(grouped), 6.3), height_ratios=(2, 1.25), layout="constrained",
    )
    figure.suptitle(
        "VisDrone recall by effective object size\n"
        f"Class-aware one-to-one matching · confidence ≥ {confidence:g} · IoU ≥ {match_iou:g}",
        fontsize=14,
    )
    for col, (split, records) in enumerate(grouped.items()):
        recall, counts = axes[:, col]
        ordered = sorted(records, key=lambda row: row["imgsz"])
        bins = ordered[0]["metrics"]["bins"]
        edges = [(row["lower_px"], row["upper_px"]) for row in bins]
        x = np.arange(len(edges))
        width = 0.76 / len(ordered)
        for i, record in enumerate(ordered):
            bins = record["metrics"]["bins"]
            if [(row["lower_px"], row["upper_px"]) for row in bins] != edges:
                raise ValueError(f"尺度区间不一致：{split}")
            color = COLORS[i % len(COLORS)]
            offset = width * (i - (len(ordered) - 1) / 2)
            label = f"{record['imgsz']} px input"
            recall.plot(x + offset, _rates(bins, "recall"), "o-", color=color, label=label, linewidth=1.8)
            n = [row["ground_truth_count"] for row in bins]
            bars = counts.bar(x + offset, n, color=color, width=width * 0.9)
            counts.bar_label(bars, labels=[f"{value:,}" for value in n], padding=2, fontsize=8)
        labels = [f"≥{lo:g}" if hi is None else f"[{lo:g}, {hi:g})" for lo, hi in edges]
        recall.set_title(SPLIT_TITLES.get(split, split), loc="left", fontweight="bold")
        recall.set_ylim(-0.025, 1.02)
        recall.yaxis.set_major_formatter(PercentFormatter(1))
        recall.legend(loc="upper right", frameon=False)
        counts.set_xticks(x, labels)
        counts.set_xlabel("Effective equivalent box side (px)")
        counts.margins(y=0.19)
        _style_axis(recall)
        _style_axis(counts)
    axes[0, 0].set_ylabel("Recall")
    axes[1, 0].set_ylabel("Evaluable annotations (n)")
    figure.savefig(output, dpi=170)
    plt.close(figure)


def plot_thresholds(rows, selected, output, *, confidence, match_iou):
    """上图比较选参指标，下图展示漏检目标在阈值两侧的实际数量。"""
    rows = sorted(rows, key=lambda row: row["threshold_px"])
    thresholds = [row["threshold_px"] for row in rows]
    figure, (rates_axis, counts_axis) = plt.subplots(
        2, 1, figsize=(10.2, 7), sharex=True, height_ratios=(1.8, 1), layout="constrained",
    )
    figure.suptitle(
        "VisDrone scale threshold · independent parameter set · 640 px input\n"
        f"Confidence ≥ {confidence:g} · IoU ≥ {match_iou:g} · below means strictly smaller",
        fontsize=14,
    )
    for label, values, color in (
        ("Share of misses below threshold", _rates(rows, "miss_sensitivity"), COLORS[0]),
        ("Recall at / above threshold", _rates(rows, "above_recall"), COLORS[1]),
        ("Share of matched objects below threshold", [1 - x for x in _rates(rows, "match_specificity")], COLORS[2]),
        ("Balanced accuracy", _rates(rows, "balanced_accuracy"), COLORS[3]),
    ):
        rates_axis.plot(thresholds, values, "o-", label=label, color=color, linewidth=1.8)
    rates_axis.yaxis.set_major_formatter(PercentFormatter(1))
    rates_axis.set_ylim(-0.02, 1.02)
    rates_axis.set_ylabel("Rate")
    rates_axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.025), ncols=2, frameon=False, fontsize=9)
    below = [row["below_missed"] for row in rows]
    above = [row["above_missed"] for row in rows]
    width = min((b - a for a, b in zip(thresholds, thresholds[1:])), default=4) * 0.7
    bars = counts_axis.bar(thresholds, below, width, label="Missed below", color=COLORS[0])
    counts_axis.bar(thresholds, above, width, bottom=below, label="Missed at / above", color="#d6dfe4")
    counts_axis.bar_label(
        bars, labels=[f"{value:,}" if value else "" for value in below], label_type="center",
        color="white", fontsize=8,
    )
    counts_axis.set_ylabel("Missed annotations (n)")
    counts_axis.set_xlabel("Threshold for effective equivalent side (px)")
    counts_axis.set_xticks(thresholds)
    counts_axis.margins(y=0.22)
    counts_axis.legend(loc="upper left", frameon=False, ncols=2, fontsize=9)
    for axis in (rates_axis, counts_axis):
        _style_axis(axis)
        if selected is not None:
            axis.axvline(selected["threshold_px"], color="#31383a", linestyle="--", linewidth=1, zorder=0)
    if selected is not None:
        rates_axis.set_title(f"Selected threshold: {selected['threshold_px']:g} px", loc="right", fontsize=10)
    figure.savefig(output, dpi=170)
    plt.close(figure)


def make_plots(directory):
    """只读取已生成的尺度统计和冻结配置，不调用检测器。"""
    result = json.loads((directory / "scale_summary.json").read_text(encoding="utf-8"))
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    settings = dict(confidence=config["operating_conf"], match_iou=config["match_iou"])
    plot_recall(result["reports"], directory / "scale_recall.png", **settings)
    if result["thresholds"]:
        plot_thresholds(result["thresholds"], result["selected_threshold"],
                        directory / "scale_thresholds.png", **settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="包含 config.json 与 scale_summary.json 的运行目录")
    make_plots(parser.parse_args().run)
