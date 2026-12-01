"""从已完成的 Oracle 记录复现可视化案例。此入口只读已有推理结果。"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as effects
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

from run_experiment import ROOT
from map_yolo.oracle import box_iou
from map_yolo.visdrone import CLASS_NAMES


CASE_NAMES = {
    "recovered": "Recovered after crop",
    "still_missed": "Missed by both routes",
    "lost": "Matched full-frame, missed after crop",
}
GT_COLOR = "#e63ea8"
PRED_COLOR = "#22d9ff"
WINDOW_COLOR = "#fbbf24"


def crop_at(record, side):
    """每个目标在 JSONL 中应只有一个指定尺寸的裁剪记录。"""
    matching = [crop for crop in record["crops"] if crop["side"] == side]
    if len(matching) != 1:
        raise ValueError(f"标注 {record['annotation_id']} 的 {side} px 裁剪缺失或重复")
    return matching[0]


def choose_side(records, sides):
    """默认画极小目标匹配数最多的尺寸。匹配数相同时选较小尺寸。"""
    tiny = [row for row in records if row["tiny"]]
    cohort = tiny or records
    return min(sides, key=lambda side: (-sum(crop_at(row, side)["work_matched"] for row in cohort), side))


def _failure_evidence(row, crop, match_iou, work_conf):
    """优先显示达到位置阈值的异类框，再显示低置信度同类框。"""
    candidates = [
        dict(detection, iou=box_iou(detection["xyxy"], row["gt_xyxy"]))
        for detection in crop["detections"]
    ]
    wrong_class = [
        d for d in candidates
        if d["class_id"] != row["category_id"] and d["confidence"] > work_conf and d["iou"] >= match_iou
    ]
    if wrong_class:
        return "wrong_class", max(wrong_class, key=lambda d: (d["iou"], d["confidence"]))
    if crop["ap_match"]:
        return "low_confidence", crop["ap_match"]
    overlaps = [d for d in candidates if d["iou"] > 0]
    if overlaps:
        return "weak_evidence", max(overlaps, key=lambda d: (d["iou"], d["confidence"]))
    return "no_overlap", None


def choose_examples(records, side, match_iou, work_conf):
    """按结果分组，在极小目标和车辆优先的子集中取有效尺度接近中位数的样本。"""
    grouped = {key: [] for key in CASE_NAMES}
    for row in records:
        crop = crop_at(row, side)
        base_found = row["baseline"]["work_matched"]
        crop_found = crop["work_matched"]
        if crop_found and not base_found:
            grouped["recovered"].append((row, crop, "match", crop["work_match"]))
        elif not crop_found:
            reason, evidence = _failure_evidence(row, crop, match_iou, work_conf)
            grouped["lost" if base_found else "still_missed"].append((row, crop, reason, evidence))

    chosen = {}
    for outcome, candidates in grouped.items():
        if not candidates:
            continue
        pool = [item for item in candidates if item[0]["tiny"]] or candidates
        pool = [item for item in pool if 3 <= item[0]["category_id"] <= 10] or pool
        if outcome != "recovered":
            for reason in ("wrong_class", "low_confidence", "weak_evidence", "no_overlap"):
                preferred = [item for item in pool if item[2] == reason]
                if preferred:
                    pool = preferred
                    break
        midpoint = statistics.median(item[0]["baseline"]["equivalent_side_px"] for item in pool)
        chosen[outcome] = min(
            pool,
            key=lambda item: (abs(item[0]["baseline"]["equivalent_side_px"] - midpoint), item[0]["annotation_id"]),
        )
    return chosen


def _box(axis, box, color, *, solid=True):
    x1, y1, x2, y2 = box
    rect = Rectangle(
        (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color,
        linestyle="-" if solid else (0, (3, 2)), linewidth=2,
    )
    rect.set_path_effects([effects.Stroke(linewidth=3.6, foreground="#111827"), effects.Normal()])
    axis.add_patch(rect)


def _panel(axis, image, extent, ground_truth, pred=None, window=None):
    left, top, right, bottom = extent
    axis.imshow(image, extent=(left, right, bottom, top), interpolation="nearest")
    _box(axis, ground_truth, GT_COLOR)
    if pred:
        _box(axis, pred["xyxy"], PRED_COLOR, solid=False)
    if window:
        _box(axis, window, WINDOW_COLOR, solid=False)
    axis.set_xlim(left, right)
    axis.set_ylim(bottom, top)
    axis.set_axis_off()


def _pred_text(pred):
    if pred is None:
        return "No overlapping crop prediction"
    name = CLASS_NAMES[pred["class_id"] - 1]
    return f"{name} · score {pred['confidence']:.3f} · IoU {pred['iou']:.3f}"


def plot_case(outcome, item, image_path, output, *, work_conf, match_iou):
    """同时画出完整输入、真值窗口和小目标细节。所有框仍使用原图坐标。"""
    row, crop, reason, evidence = item
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    if image.size != (row["width"], row["height"]):
        raise ValueError(f"源图尺寸与记录不一致：{image_path.name}")
    gt = row["gt_xyxy"]
    window = crop["crop_xyxy"]
    pixels = image.crop(window)
    base = row["baseline"]
    fig = plt.figure(figsize=(13, 5.5), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=(1.48, 1, 1), height_ratios=(1, 0.12))
    axes = [fig.add_subplot(grid[0, column]) for column in range(3)]
    footer_axis = fig.add_subplot(grid[1, :])
    footer_axis.set_axis_off()
    title = (
        f"{CASE_NAMES[outcome]} · Oracle diagnostic\n"
        f"{row['image']}   ·   label {row['annotation_id']}   ·   "
        f"{CLASS_NAMES[row['category_id'] - 1]}   ·   {base['equivalent_side_px']:.2f} px in full-frame input"
    )
    fig.suptitle(title, fontsize=14, fontweight="bold")
    _panel(axes[0], image, (0, 0, row["width"], row["height"]), gt, base["work_match"], window)
    axes[0].set_title(f"Full image\n{'Matched' if base['work_matched'] else 'Missed'} at work point", fontsize=11)
    _panel(axes[1], pixels, window, gt, evidence)
    axes[1].set_title(f"Oracle window · {crop['width']} × {crop['height']} px\n"
                      f"{'Matched' if crop['work_matched'] else 'Missed'} at work point", fontsize=11)
    _panel(axes[2], pixels, window, gt, evidence)
    x1, y1, x2, y2 = gt
    padding = max(x2 - x1, y2 - y1, 8) * 1.2
    axes[2].set_xlim(max(window[0], x1 - padding), min(window[2], x2 + padding))
    axes[2].set_ylim(min(window[3], y2 + padding), max(window[1], y1 - padding))
    axes[2].set_title(f"Detail · {_pred_text(evidence)}", fontsize=9.5, wrap=True)
    legends = [
        Rectangle((0, 0), 1, 1, fill=False, ec=color, lw=2, label=label)
        for color, label in (
            (GT_COLOR, "Ground truth"), (PRED_COLOR, "Shown prediction"), (WINDOW_COLOR, "Oracle window"),
        )
    ]
    footer_axis.legend(handles=legends, loc="center", bbox_to_anchor=(0.5, 0.72),
                       ncols=3, frameon=False, fontsize=10)
    footer = (
        f"Work point: score > {work_conf:g}, same class, IoU ≥ {match_iou:g}   ·   "
        f"Evidence: {reason.replace('_', ' ')}   ·   Both routes used the same checkpoint"
    )
    footer_axis.text(0.5, 0.2, footer, ha="center", va="center", fontsize=9, color="#475569")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def read_completed_run(run):
    """核对成功状态、记录文件摘要和目标数量，避免画到尚未写完的轮次。"""
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "completed":
        raise ValueError(f"Oracle 轮次尚未完成：{run}")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    path = run / "oracle_targets.jsonl"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != manifest["sha256_results"]:
        raise ValueError("Oracle 记录文件摘要不匹配")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != manifest["target_count"]:
        raise ValueError("Oracle 目标记录数量不匹配")
    return manifest, cfg, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已完成的 Oracle 输出目录")
    parser.add_argument("--side", type=int, help="指定窗口边长。默认选择极小目标匹配数最多的边长")
    args = parser.parse_args()
    run = ROOT / args.run
    manifest, cfg, rows = read_completed_run(run)
    side = args.side if args.side is not None else choose_side(rows, cfg["crop_sides"])
    if side not in cfg["crop_sides"]:
        parser.error(f"指定边长没有实验记录：{side}")
    cases = choose_examples(rows, side, cfg["match_iou"], cfg["operating_conf"])
    selection = {"crop_side": side, "cases": {}}
    for outcome, item in cases.items():
        row, crop, reason, evidence = item
        image_path = Path(manifest["image_root"]) / row["image"]
        with image_path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["sha256_images"][row["image"]]:
            raise ValueError(f"Oracle 源图摘要不匹配：{row['image']}")
        name = f"oracle_case_{outcome}.png"
        plot_case(
            outcome, item, image_path, run / name,
            work_conf=cfg["operating_conf"], match_iou=cfg["match_iou"],
        )
        selection["cases"][outcome] = {
            "image": row["image"], "annotation_id": row["annotation_id"], "category_id": row["category_id"],
            "tiny": row["tiny"], "equivalent_side_px": row["baseline"]["equivalent_side_px"],
            "crop_xyxy": crop["crop_xyxy"], "gt_xyxy": row["gt_xyxy"], "evidence_type": reason,
            "crop_evidence": evidence, "full_detection": row["baseline"]["work_match"], "asset": name,
        }
    (run / "oracle_case_selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"Oracle 案例已绘制，边长 {side} px，输出 {len(cases)} 张")


if __name__ == "__main__":
    main()
