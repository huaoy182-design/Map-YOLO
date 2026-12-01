"""从已转换的数据统计绘制原图与缩放后目标尺寸分布。"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


INTERVALS = ("[0,2)", "[2,4)", "[4,8)", "[8,16)", "[16,32)", "[32,64)", "[64,inf)")


def plot(statistics, output):
    """以每个拆分内比例比较分布，避免大拆分掩盖小拆分。"""
    positions = np.arange(len(INTERVALS))
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 8), sharex=True, sharey=True, layout="constrained")
    charts = (("official_train", "Official train"), ("development", "Development"),
              ("parameters", "Parameter selection"), ("official_val", "Held-out official validation"))
    series = (("original", "Original", "#789187"), ("640", "640", "#125b83"), ("1280", "1280", "#ce782f"))
    for axis, (split, title) in zip(axes.flat, charts):
        for offset, (key, label, color) in zip((-0.25, 0, 0.25), series):
            size_histogram = statistics[split]["size_histograms"][key]["equivalent"]
            counts = np.array([size_histogram.get(interval, 0) for interval in INTERVALS])
            axis.bar(positions + offset, counts / max(1, counts.sum()) * 100, width=0.23, color=color, label=label)
        axis.set_title(f"{title} · {statistics[split]['images']:,} images", loc="left")
        axis.grid(axis="y", alpha=0.25)
    axes[0, 0].legend(frameon=False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Share of annotations (%)")
    for axis in axes[-1]:
        axis.set_xticks(positions, ("0–2", "2–4", "4–8", "8–16", "16–32", "32–64", "≥64"))
        axis.set_xlabel("Equivalent box side (px)")
    figure.suptitle("VisDrone target sizes before and after YOLO image scaling", fontsize=15)
    figure.savefig(output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(json.loads(args.statistics.read_text(encoding="utf-8")), args.output)
