"""在预测文件落盘后关联 VisDrone 标注，写入逐目标、分桶与选参结果。"""

import argparse
import csv
import statistics
from pathlib import Path

from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json, read_rows
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation
from map_yolo.scale_metrics import analyze_scales


def read_predictions(path, images):
    """按唯一文件名匹配，确认尺寸一致，逐类评价只接受正面积且有限的框。"""
    by_name = {Path(im["file_name"]).name: im for im in images}
    predictions, times, empty = {}, [], 0
    for row in read_rows(path):
        image = by_name[row["image"]]
        image_id = image["id"]
        if image_id in predictions or (image["width"], image["height"]) != (row["width"], row["height"]):
            raise ValueError(f"预测图像重复或尺寸不匹配：{row['image']}")
        boxes = []
        for d in row["detections"]:
            x1, y1, x2, y2 = d["xyxy"]
            if x1 >= x2 or y1 >= y2:
                empty += 1
            else:
                boxes.append(d)
        predictions[image_id] = boxes
        times.append(row)
    if len(predictions) != len(by_name):
        raise ValueError(f"预测集未覆盖整个拆分：{path}")
    return predictions, dict(mean_e2e_ms=statistics.mean(r["e2e_ms"] for r in times),
                             mean_inference_ms=statistics.mean(r["inference_ms"] for r in times),
                             degenerate_predictions=empty)


def analyze(directory):
    cfg = read_json(directory / "config.json")
    dataset = (ROOT / cfg["dataset"]).parent
    thresholds = None
    reports = []
    for split in cfg["splits"]:
        label_path = dataset / f"{split}.json"
        original = read_json(label_path)
        for size in cfg["imgsz"]:
            raw = {}
            times = {}
            for score in ("work", "ap"):
                raw[score], times[score] = read_predictions(
                    directory / f"{split}-{size}-{score}.jsonl", original["images"],
                )
            truth, preds, audit = prepare_visdrone_evaluation(
                original, raw, category_id_map={i: i + 1 for i in range(10)},
            )
            summary, targets = analyze_scales(
                truth, preds["work"], preds["ap"], imgsz=size, iou_threshold=cfg["match_iou"],
                max_detections=cfg["max_det"], bins=(0, 2, 4, 8, 16, 32, 64), thresholds=cfg["thresholds"],
            )
            description = dict(split=split, imgsz=size, audit=audit, times=times, metrics=summary,
                               annotations_sha256=sha256(label_path))
            reports.append(description)
            save_json(directory / f"{split}-{size}-scale.json", description)
            with (directory / f"{split}-{size}-targets.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(targets[0]))
                writer.writeheader()
                writer.writerows(targets)
            if split == "parameters" and size == 640:
                thresholds = summary["thresholds"]
    eligible = [row for row in (thresholds or []) if row["balanced_accuracy"] is not None]
    # 参数集的平衡准确率并列时，选较小阈值以减少候选负担。
    best = max(eligible, key=lambda row: (row["balanced_accuracy"], -row["threshold_px"]), default=None)
    save_json(directory / "scale_summary.json", dict(reports=reports, thresholds=thresholds,
                                                    selected_threshold=best))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    analyze(parser.parse_args().predictions)
