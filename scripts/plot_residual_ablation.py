"""从候选消融实测日志绘制覆盖曲线、单因子差异和可检查的空裁剪案例。"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from run_experiment import ROOT, save_json, sha256
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


CURVES = (
    ("reference", "Single median", "#334155"),
    ("median_multiscale", "Multiscale median", "#216a91"),
    ("gaussian_single", "Single Gaussian", "#279170"),
    ("response_ranking", "Response ranking", "#9467ac"),
    ("adaptive_crop", "Adaptive crop size", "#c16d26"),
)
CASES = (
    ("median_multiscale", "development", "0000257_01607_d_0000050.jpg", 4, "Painted road line"),
    ("reference", "development", "0000007_05499_d_0000037.jpg", 2, "Tree shade beside an unpaved road"),
    ("median_multiscale", "development", "0000007_04999_d_0000036.jpg", 3, "Grass and vegetation texture"),
    ("median_multiscale", "development", "0000042_02421_d_0000076.jpg", 2, "Building ledge"),
)
COLORS = {"development": "#216a91", "parameters": "#c16d26"}
CROP_COLOR = "#fbbf24"
RESPONSE_COLOR = "#f150b6"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def draw_curves(rows, cfg, destination):
    """同时展示总覆盖、极小目标覆盖和平均去重面积，保留预算对应关系。"""
    budgets = cfg["budgets"]
    stages = cfg["splits"]
    figure, axes = plt.subplots(len(stages), 3, figsize=(14.8, 4.25 * len(stages)), squeeze=False,
                               sharex=True, sharey=True, layout="constrained")
    lookup = {(row["profile"], row["split"], row["budget"]): row for row in rows}
    columns = (
        ("candidate_recall", "All target coverage"),
        ("tiny_recall", f"Targets <{cfg['tiny_px']:g} px coverage"),
        ("mean_crop_ratio", "Mean image area in crop union"),
    )
    x = np.arange(len(budgets))
    for row_index, split in enumerate(stages):
        for col_index, (key, title) in enumerate(columns):
            axis = axes[row_index, col_index]
            for profile, label, color in CURVES:
                if (profile, split, budgets[0]) not in lookup:
                    continue
                values = [lookup[profile, split, budget][key] for budget in budgets]
                values = [np.nan if value is None else value * 100 for value in values]
                axis.plot(x, values, "o-", label=label, color=color, linewidth=2, markersize=4.5)
            axis.set_title(f"{split.capitalize()} · {title}", loc="left", fontsize=11.5)
            axis.set_xticks(x, budgets)
            axis.set_ylim(0, 105)
            axis.grid(axis="y", alpha=0.24)
            if col_index == 0:
                axis.set_ylabel("Percent (%)")
            if row_index == len(stages) - 1:
                axis.set_xlabel("Maximum number of crop windows")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, loc="outside lower center", ncols=len(labels))
    figure.suptitle(f"Residual proposals · a covered target has ≥{cfg['coverage']:.0%} in one crop",
                    fontsize=15)
    figure.savefig(destination, dpi=165)
    plt.close(figure)


def draw_deltas(rows, cfg, budget, destination):
    """每项按其父配置算差值，同图显示面积改变引入的影响。"""
    subset = [row for row in rows if row["budget"] == budget]
    names = list(dict.fromkeys(row["profile"] for row in subset if row["parent"] is not None))
    lookup = {(row["profile"], row["split"]): row for row in subset}
    figure, axes = plt.subplots(1, 2, figsize=(12.6, max(5, 0.34 * len(names) + 2.2)),
                               sharey=True, layout="constrained")
    positions = np.arange(len(names))
    for axis, metric, label in zip(
        axes, ("tiny_recall", "mean_crop_ratio"), ("Tiny-target coverage", "Crop union area"),
    ):
        for split, offset in zip(cfg["splits"], np.linspace(-0.15, 0.15, len(cfg["splits"]))):
            values = []
            for name in names:
                row = lookup[name, split]
                parent = lookup[row["parent"], split]
                values.append(np.nan if row[metric] is None or parent[metric] is None
                              else 100 * (row[metric] - parent[metric]))
            axis.scatter(values, positions + offset, label=split.capitalize(), color=COLORS.get(split), s=27)
        axis.axvline(0, color="#64748b", lw=1)
        axis.grid(axis="x", alpha=0.22)
        axis.set_title(label, loc="left")
        axis.set_xlabel("Change from parent (percentage points)")
    axes[0].set_yticks(positions, [name.replace("_", " ") for name in names])
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False)
    figure.suptitle(f"Single-change comparisons at a budget of {budget} crops", fontsize=15)
    figure.savefig(destination, dpi=165)
    plt.close(figure)


def _coverage(annotation, crop):
    left, top, width, height = annotation["bbox"]
    x1, y1, x2, y2 = crop
    overlap_w = max(0, min(left + width, x2) - max(left, x1))
    overlap_h = max(0, min(top + height, y2) - max(top, y1))
    return overlap_w * overlap_h / (width * height)


def review_cases(run, cfg, manifest, cases=CASES):
    """从落盘候选与过滤后的标注复核选中窗口的实际覆盖。"""
    dataset_dir = (ROOT / cfg["dataset"]).parent
    loaded = {}
    candidates = {}
    resolved = []
    for profile, split, name, rank, visible in cases:
        if split not in loaded:
            annotation_path = dataset_dir / f"{split}.json"
            if sha256(annotation_path) != manifest["label_sha256"][split]:
                raise ValueError(f"案例标注指纹与实验归档不同：{split}")
            original = read_json(annotation_path)
            labels, _, _ = prepare_visdrone_evaluation(original, {})
            ids = {row["file_name"]: row["id"] for row in labels["images"]}
            groups = defaultdict(list)
            for annotation in labels["annotations"]:
                if not annotation["iscrowd"]:
                    groups[annotation["image_id"]].append(annotation)
            loaded[split] = (Path(original["image_root"]), ids, groups)
        key = (profile, split)
        if key not in candidates:
            with (run / f"{profile}-{split}.jsonl").open(encoding="utf-8") as stream:
                candidates[key] = {row["image"]: row for row in map(json.loads, stream)}
        row = candidates[key][name]
        if not 1 <= rank <= len(row["windows"]):
            raise ValueError(f"案例候选排序超出范围：{name} rank={rank}")
        selected = row["windows"][rank - 1]
        image_root, ids, groups = loaded[split]
        image_path = image_root / name
        fractions = [_coverage(annotation, selected["box"]) for annotation in groups[ids[name]]]
        source_fractions = [_coverage(annotation, selected["source_box"]) for annotation in groups[ids[name]]]
        covered = sum(value >= cfg["coverage"] for value in fractions)
        resolved.append(dict(profile=profile, split=split, image=name, image_path=image_path.as_posix(),
                             image_sha256=sha256(image_path), rank=rank, visible_structure=visible,
                             width=row["width"], height=row["height"], **selected,
                             eligible_targets=len(fractions), targets_covered=covered,
                             best_target_coverage=max(fractions, default=0),
                             best_source_box_coverage=max(source_fractions, default=0)))
    return resolved


def _rect(axis, box, color, offset=(0, 0)):
    x1, y1, x2, y2 = box
    axis.add_patch(Rectangle((x1 - offset[0] - 0.5, y1 - offset[1] - 0.5), x2 - x1, y2 - y1,
                             linewidth=2.0, edgecolor=color, facecolor="none"))


def draw_cases(cases, threshold, destination):
    """并排呈现原图位置和同一窗口像素，不在图中推断成因。"""
    figure, axes = plt.subplots(len(cases), 2, figsize=(11.8, 3.2 * len(cases)), squeeze=False,
                               gridspec_kw={"width_ratios": (1.65, 1)}, layout="constrained")
    for (context, detail), row in zip(axes, cases):
        frame = Image.open(row["image_path"]).convert("RGB")
        if frame.size != (row["width"], row["height"]):
            raise ValueError(f"案例图像尺寸与记录不同：{row['image']}")
        box = row["box"]
        context.imshow(frame)
        _rect(context, box, CROP_COLOR)
        _rect(context, row["source_box"], RESPONSE_COLOR)
        context.set_title(f"{row['visible_structure']} · {row['image']}", loc="left", fontsize=11.5)
        detail.imshow(frame.crop(box))
        _rect(detail, row["source_box"], RESPONSE_COLOR, box[:2])
        profile = row["profile"].replace("_", " ")
        detail.set_title(f"{profile} · proposal #{row['rank']}\n"
                         f"{row['targets_covered']} targets reach ≥{threshold:.0%} coverage",
                         loc="left", fontsize=10.5)
        for axis in (context, detail):
            axis.set_axis_off()
    handles = [Rectangle((0, 0), 1, 1, fill=False, linewidth=2, edgecolor=color, label=label)
               for color, label in ((CROP_COLOR, "Crop window"), (RESPONSE_COLOR, "Residual component bounds"))]
    figure.legend(handles=handles, frameon=False, loc="outside lower center", ncols=2)
    figure.suptitle("Residual proposals with no covered eligible target", fontsize=15)
    figure.savefig(destination, dpi=165)
    plt.close(figure)


def launch(run, budget=12, include_cases=True):
    cfg = read_json(run / "config.json")
    manifest = read_json(run / "manifest.json")
    if manifest["status"] != "completed":
        raise ValueError("候选消融运行尚未完成")
    if budget not in cfg["budgets"]:
        raise ValueError(f"日志没有记录预算 {budget}")
    rows = read_json(run / "summary.json")
    draw_curves(rows, cfg, run / "crop_budget_coverage.png")
    draw_deltas(rows, cfg, budget, run / "single_change_ablation.png")
    if include_cases:
        cases = review_cases(run, cfg, manifest)
        if any(row["targets_covered"] for row in cases):
            raise ValueError("空裁剪的案例选择与本次数据不一致")
        save_json(run / "candidate_failure_cases.json", dict(coverage=cfg["coverage"], cases=cases))
        draw_cases(cases, cfg["coverage"], run / "candidate_failure_cases.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已完成的候选消融运行目录")
    parser.add_argument("--budget", type=int, default=12, help="绘制单因子差值的预算")
    parser.add_argument("--skip-cases", action="store_true", help="只绘制曲线和单因子差异")
    args = parser.parse_args()
    launch(args.run, args.budget, not args.skip_cases)
