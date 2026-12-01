"""从完整的精度评价和独立测速文件绘制第三阶段对照图。"""

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from run_experiment import save_json, sha256


LABELS = {
    "A": "A · Full 640",
    "B": "B · Full 1280",
    "C": "C · SAHI grid",
    "D": "D · Random crops",
    "E": "E · Stage 2 fixed crops",
    "F": "F · Multiscale residual",
    "G": "G · Scale-aware branches",
    "EN": "E · Stage 2 native",
}
COLORS = dict(A="#576274", B="#8897a8", C="#007b8d", D="#8064a2",
              E="#b8702e", F="#43855b", G="#ba4664", EN="#ba9978")
SEEDS = ("D7", "D19", "D42")
SEED_STYLE = {"D7": ("^", "--", "#6f589b"), "D19": ("s", ":", "#9376af"),
              "D42": ("d", "-.", "#aa82a8")}
FIXED = ("C", "D", "E", "F", "G")
SUMMARY = ("A", "B", *FIXED, "EN")
SPLITS = {"parameters": "Independent parameter set", "official_val": "Official VisDrone validation"}
METRICS = (
    "overall_ap50", "overall_ap50_95", "overall_recall", "overall_false_positives",
    "tiny_ap50_95", "tiny_recovered_fraction", "tiny_recovered", "tiny_lost",
    "candidate_tiny_recall", "candidate_mean_crop_area_ratio", "candidate_mean_windows",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_evaluation(path):
    """读取评价表。缺失指标保留为 NaN，使曲线断开。"""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["method"], int(row["budget"])
            if key in rows:
                raise ValueError(f"评价表有重复方法或预算：{key}")
            rows[key] = {name: float(row[name]) if row.get(name) else math.nan for name in METRICS}
            rows[key]["image_count"] = int(row["image_count"])
    if len({row["image_count"] for row in rows.values()}) != 1:
        raise ValueError("方法间的评价图像数不同，无法绘制统一对照")
    return rows


def read_timing(run, split):
    """只有完整且指纹一致的独立测速进入推理耗时图。"""
    folder = run / split
    path, manifest_path = folder / "timing_summary.json", folder / "timing_manifest.json"
    if not (path.is_file() and manifest_path.is_file()):
        return None, {}
    manifest = read_json(manifest_path)
    if manifest.get("status") != "completed":
        return None, {}
    if manifest.get("config_sha256") != sha256(run / "config.json"):
        raise ValueError("测速记录和精度评价使用了不同配置")
    if manifest["raw_sha256"] != sha256(folder / "timing.jsonl"):
        raise ValueError("测速原始文件的 SHA-256 与清单不一致")
    rows = {(row["method"], row["budget"]): row for row in read_json(path)}
    if sum(row["num_requests"] for row in rows.values()) != manifest["num_requests"]:
        raise ValueError("测速汇总和清单的请求数不同")
    return path, rows


def stats(rows, method, budget, field):
    """随机组用固定种子的算术均值和最小–最大范围，三个种子缺一则留空。"""
    members = SEEDS if method == "D" else (method,)
    values = [rows.get((member, budget), {}).get(field, math.nan) for member in members]
    if not all(math.isfinite(value) for value in values):
        return math.nan, math.nan, math.nan
    return statistics.mean(values), min(values), max(values)


def plot_header(axis, title, xlabel, ylabel):
    axis.set_title(title, loc="left", fontweight="bold")
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(alpha=0.22)


def save_figure(figure, path):
    figure.savefig(path, dpi=170, facecolor="white")
    plt.close(figure)


def draw_coverage(rows, cfg, title, destination):
    """同时显示极小目标覆盖、去重面积与每图实用窗口数。"""
    figure, axes = plt.subplots(1, 3, figsize=(13.8, 4.8), layout="constrained")
    budgets = cfg["budgets"]
    x = np.arange(len(budgets))
    panes = (
        ("candidate_tiny_recall", "Tiny-target coverage", "Covered targets (%)", 100),
        ("candidate_mean_crop_area_ratio", "Crop union area", "Mean image area (%)", 100),
        ("candidate_mean_windows", "Actual crop windows", "Mean windows per image", 1),
    )
    for axis, (field, name, ylabel, scale) in zip(axes, panes):
        for method in FIXED:
            values = np.array([stats(rows, method, budget, field) for budget in budgets]) * scale
            if np.isfinite(values[:, 0]).any():
                axis.plot(x, values[:, 0], "o-", label=LABELS[method], color=COLORS[method],
                          linewidth=2, markersize=4)
            if method == "D":
                axis.fill_between(x, values[:, 1], values[:, 2], color=COLORS[method], alpha=0.15)
        if scale == 100:
            axis.set_ylim(0, 105)
        else:
            axis.plot(x, budgets, linestyle=":", color="#64748b", linewidth=1)
        axis.set_xticks(x, budgets)
        plot_header(axis, name, "Maximum crop budget", ylabel)
    figure.suptitle(f"{title} · fixed {cfg['crop_side']} px windows\n"
                    f"Targets <{cfg['tiny_px']:g} px at {cfg['imgsz']} input · "
                    f"coverage ≥{cfg['coverage']:.0%} in one window · shaded band is the random-seed range")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        figure.legend(handles, labels, loc="outside lower center", ncols=len(handles), frameon=False)
    save_figure(figure, destination)


def draw_comparison(rows, cfg, title, budget, destination):
    """在固定上限列出质量、极小目标找回和工作点误报。"""
    figure, axes = plt.subplots(1, 4, figsize=(17.5, 6.35), sharey=True, layout="constrained")
    methods = [(method, 0 if method in ("A", "B") else 24 if method == "EN" else budget)
               for method in SUMMARY]
    methods = [(method, k) for method, k in methods if
               any((m, k) in rows for m in (SEEDS if method == "D" else (method,)))]
    y = np.arange(len(methods))
    panes = (
        ("overall_ap50_95", "All-target mAP50:95", "AP (%)", 100),
        ("tiny_ap50_95", f"AP50:95 at <{cfg['tiny_px']:g} px", "AP (%)", 100),
        ("tiny_recovered_fraction", "Tiny-target recovery", "Baseline misses recovered (%)", 100),
        ("overall_false_positives", "False positives at work threshold", "Count", 1),
    )
    for axis, (field, name, label, scale) in zip(axes, panes):
        for place, (method, k) in zip(y, methods):
            value, low, high = (item * scale for item in stats(rows, method, k, field))
            if math.isfinite(value):
                axis.barh(place, value, color=COLORS[method], height=0.63)
                if high > low:
                    axis.errorbar(value, place, xerr=[[value - low], [high - value]],
                                  fmt="none", capsize=3, ecolor="#334155")
                text = f"{value:.2f}" if scale == 100 else f"{value:,.0f}"
                axis.annotate(text, (high, place), xytext=(5, 0), textcoords="offset points", va="center")
        axis.margins(x=0.23)
        axis.set_xlim(left=0)
        plot_header(axis, name, label, "")
    axes[0].set_yticks(y, [LABELS[method] + (f" ({k} cap)" if k else "") for method, k in methods])
    axes[0].invert_yaxis()
    figure.suptitle(f"{title} · budget cap of {budget} for fixed-window methods\n"
                    f"Work confidence {cfg['operating_conf']:g} · E native shown at its native cap · "
                    "random bars average seeds with min–max whiskers")
    save_figure(figure, destination)


def draw_latency(rows, timing, cfg, title, destination):
    """每个点由同一方法/预算的精度及独立请求实测耗时构成。"""
    figure, axis = plt.subplots(figsize=(10.5, 6.65), layout="constrained")
    count = 0
    subsets = set()
    for method in ("A", "B", "C", *SEEDS, "E", "F", "G", "EN"):
        points = []
        for key, stats_row in sorted(timing.items()):
            if key[0] != method or key not in rows:
                continue
            ap = rows[key]["tiny_ap50_95"]
            latency = stats_row["median_e2e_ms"]
            if math.isfinite(ap) and math.isfinite(latency):
                points.append((key[1], latency, 100 * ap))
                subsets.add((stats_row["num_images"], stats_row["num_requests"]))
        if not points:
            continue
        count += len(points)
        family = "D" if method in SEEDS else method
        display = f"D · Random seed {method[1:]}" if method in SEEDS else LABELS[method]
        _, x, y = zip(*points)
        marker, linestyle, color = SEED_STYLE.get(method, ("o", "-", COLORS[family]))
        axis.plot(x, y, marker=marker, color=color, label=display,
                  linestyle=linestyle if len(x) > 1 else "None", linewidth=1.6,
                  markersize=5 if family != "G" else 7, alpha=0.75 if family == "D" else 0.95)
        if family == "G":
            for budget, xx, yy in points:
                if budget in (1, 4, 8, 16, 32):
                    axis.annotate(str(budget), (xx, yy), xytext=(5, 5), textcoords="offset points",
                                  fontsize=8, color=COLORS[family])
    if not count:
        plt.close(figure)
        return 0
    data = ", ".join(f"{images} images / {requests} requests" for images, requests in sorted(subsets))
    plot_header(axis, f"{title} · measured latency vs. accuracy",
                "Median single-image end-to-end latency (ms)",
                f"AP50:95 for targets <{cfg['tiny_px']:g} px (%)")
    axis.text(0.01, -0.15, f"Timing per setting: {data}. G labels are crop-budget caps.",
              transform=axis.transAxes, fontsize=9, color="#475569")
    axis.legend(loc="best", frameon=True, fontsize=8.5, ncols=2)
    save_figure(figure, destination)
    return count


def launch(run, split, budget):
    cfg = read_json(run / "config.json")
    source = run / f"evaluation-{split}.csv"
    rows = read_evaluation(source)
    timing_path, timing = read_timing(run, split)
    folder = run / "plots" / split
    folder.mkdir(parents=True, exist_ok=True)
    n_images = next(iter(rows.values()))["image_count"]
    title = f"{SPLITS.get(split, split)} ({n_images} images)"
    figures = ["crop_budget_coverage.png", f"method_comparison_budget{budget}.png"]
    draw_coverage(rows, cfg, title, folder / figures[0])
    draw_comparison(rows, cfg, title, budget, folder / figures[1])
    measured = draw_latency(rows, timing, cfg, title, folder / "tiny_ap_vs_measured_latency.png")
    if measured:
        figures.append("tiny_ap_vs_measured_latency.png")
    save_json(folder / "plot_manifest.json", dict(
        split=split, evaluation_csv=source.name, evaluation_sha256=sha256(source),
        benchmark_config_sha256=sha256(run / "config.json"),
        timing_sha256=sha256(timing_path) if timing_path else None, measured_points=measured,
        quality_groups=len(rows), comparison_budget=budget, figures=figures,
    ))
    print(f"对照图 {folder}，实测耗时点数 {measured}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", action="append", choices=tuple(SPLITS))
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    splits = args.split or [s for s in SPLITS if (args.run / f"evaluation-{s}.csv").is_file()]
    if not splits:
        parser.error("运行目录没有完整评价表")
    for split in splits:
        launch(args.run, split, args.budget)
