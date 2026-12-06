"""将已保存的逐项测量转为可复查的科研图表。"""

import argparse
import csv
import gzip
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from stage4_common import ROOT, read_json, save_json


SCALE = ROOT / "runs/specialization"
MULTI = ROOT / "runs/multiresolution"
COLORS = ("#1d5ea7", "#cc6a22", "#20876f", "#9a487c", "#626b78")
plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "axes.unicode_minus": False})


def save(fig, root, name):
    directory = root / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    fig.savefig(directory / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def scale_figures():
    screen, confirm = [read_json(SCALE / f"{s}-evaluation.json") for s in ("screen", "confirm")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for mode, color in zip(("hard_ignore", "step_weight", "sigmoid_weight"), COLORS):
        arm = sorted((r for r in screen if r["mode"] == mode), key=lambda r: r["threshold"])
        for ax, key in zip(axes, ("large_cls", "small_cls")):
            ax.plot([r["threshold"] for r in arm], [r["parameter"][key]["recall"] for r in arm], "o-",
                    label=mode, color=color)
    uniform, = [r for r in screen if r["mode"] == "uniform"]
    for ax, name, key in zip(axes, ("480 参考尺度 ≥12 px", "480 参考尺度 <12 px"), ("large_cls", "small_cls")):
        ax.axhline(uniform["parameter"][key]["recall"], label="uniform", color="#2d3540", ls="--")
        ax.set(title=name, xlabel="训练阈值（有效 px）", ylabel="参数集同类召回")
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=.25)
    axes[0].legend(fontsize=8)
    save(fig, SCALE, "threshold_screen")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True, layout="constrained")
    for size, ax in zip((320, 480, 640), axes):
        rows = [r for r in confirm if r["imgsz"] == size]
        for r, c in zip(sorted(rows, key=lambda v: (v["mode"] != "uniform", v["tag"])), COLORS):
            bins = r["official_by_scale"][1:-2]
            centers = [1, 3, 5, 7, 10, 14, 20, 28, 40, 56, 74]
            ax.plot(centers, [v["recall"] for v in bins], "o-", label=r["tag"].removeprefix(f"{size}-"), color=c)
        ax.set(title=f"网络输入 {size}", xscale="log", xlabel="实际输入等效边长（px，分箱）")
        ax.set_xticks([2, 4, 8, 16, 32, 64], [2, 4, 8, 16, 32, 64])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(fontsize=7)
        ax.grid(alpha=.25)
    axes[0].set_ylabel("官方集同类召回")
    save(fig, SCALE, "recall_by_input_scale")


def downsampling_figures():
    synthetic = defaultdict(list)
    with (MULTI / "synthetic.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            synthetic[(r["method"], int(r["longest"]), int(r["side"]))].append((float(r["robust_contrast"]), int(r["localization_win"])))
    grouped = [{"method": method, "longest": side, "target_side": t, "count": len(vals),
                "median_contrast": float(np.median([v[0] for v in vals])),
                "win_fraction": float(np.mean([v[1] for v in vals]))} for (method, side, t), vals in synthetic.items()]
    save_json(MULTI / "synthetic-summary.json", grouped)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True, layout="constrained")
    for ax, methods, title in zip(axes, (("nearest", "linear", "cubic", "area", "gaussian"),
                                         ("max", "average", "topk", "maxmin")), ("彩色缩放后求残差", "原图提取后池化")):
        for method, color in zip(methods, COLORS):
            rows = sorted((r for r in grouped if r["method"] == method and r["longest"] == 24), key=lambda r: r["target_side"])
            ax.plot([r["target_side"] for r in rows], [r["median_contrast"] for r in rows], "o-", color=color, label=method)
        ax.set(title=title, xlabel="注入目标边长（原图 px）", ylabel="残差标准化对比度（中位数）")
        ax.legend(fontsize=8)
        ax.grid(alpha=.25)
    save(fig, MULTI, "synthetic_scale_response")

    raw = read_json(MULTI / "localization-parameters.json")
    methods = sorted(raw, key=lambda k: raw[k]["budgets"]["4"]["coverage"])
    fig, ax = plt.subplots(figsize=(8.2, 5.5), layout="constrained")
    colors = [COLORS[2] if k.startswith("feature") else COLORS[0] for k in methods]
    ax.barh(methods, [raw[k]["budgets"]["4"]["coverage"] for k in methods], color=colors)
    ax.set(xlabel="极小目标候选覆盖率（4 窗口）", xlim=(0, 1))
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="x", alpha=.25)
    save(fig, MULTI, "localization_by_method")

    sizes = (640, 960, 1280, 1600, 1920, 2560, 3200)
    native = [raw[f"rgb-area-{s}"] for s in sizes]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), layout="constrained")
    for b, c in zip((2, 4, 8), COLORS):
        axes[0].plot(sizes, [r["budgets"][str(b)]["coverage"] for r in native], "o-", label=f"{b} 窗口", color=c)
    axes[0].set(ylabel="极小目标覆盖率", xlabel="名义搜索长边（px，超过原图则封顶）")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    axes[1].plot(sizes, [r["median_ms"] for r in native], "o-", color=COLORS[1])
    axes[1].set(ylabel="搜索流水线耗时中位数（ms）", xlabel="名义搜索长边（px）")
    for ax in axes:
        ax.grid(alpha=.25)
    save(fig, MULTI, "resolution_coverage_and_cost")


def pareto(methods, speed):
    ordered = sorted(methods, key=lambda k: (speed[k]["median_e2e_ms"], -methods[k]["tiny"]["ap50_95"]))
    finish, record = [], -1.0
    for k in ordered:
        score = methods[k]["tiny"]["ap50_95"]
        if score > record:
            finish.append(k)
            record = score
    return finish


def performance_figure():
    methods = read_json(MULTI / "detection-official_val.json")["methods"]
    speed = read_json(MULTI / "speed-official_val.json")
    frontier = pareto(methods, speed)
    save_json(MULTI / "pareto-official_val.json", frontier)
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    coincident = {"A2-2": (-9, -15), "B-2": (10, 9), "A1-8": (-38, -11), "A2-8": (8, 10)}
    for family, color, marker in zip(("base", "A1", "A2", "B", "C"), COLORS, ("D", "o", "s", "^", "P")):
        keys = [k for k in methods if k.startswith(family + "-")]
        x = [speed[k]["median_e2e_ms"] for k in keys]
        y = [methods[k]["tiny"]["ap50_95"] for k in keys]
        ax.scatter(x, y, color=color, marker=marker, label=family)
        for px, py, tag in zip(x, y, keys):
            separate = tag in coincident
            ax.annotate(tag if separate else tag.split("-")[-1], (px, py),
                        xytext=coincident.get(tag, (4, 2)), textcoords="offset points", fontsize=8)
    ax.plot([speed[k]["median_e2e_ms"] for k in frontier], [methods[k]["tiny"]["ap50_95"] for k in frontier],
            ls="--", color="#242a32", label="实测 Pareto 前沿")
    ax.set(xlabel="单图端到端中位时间（ms）", ylabel="极小目标 AP50:95")
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.margins(x=.08)
    ax.legend(fontsize=8)
    ax.grid(alpha=.25)
    save(fig, MULTI, "tiny_ap_pareto")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("which", choices=("scale", "downsampling", "pareto"))
    args = parser.parse_args()
    {"scale": scale_figures, "downsampling": downsampling_figures, "pareto": performance_figure}[args.which]()
