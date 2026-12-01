"""只用于离线诊断的真值居中裁剪、固定抽样与配对匹配。"""

import csv
import math
import random
from bisect import bisect_right
from pathlib import Path

from .crop import restore_predictions
from .visdrone import effective_scales
from .visdrone_metrics import _in_ignore_region


def _read_flag(value: str) -> bool:
    if value not in ("True", "False"):
        raise ValueError(f"无效的匹配状态：{value!r}")
    return value == "True"


def _read_number(value: str) -> float | None:
    return float(value) if value else None


def read_target_sample(path: Path, annotations: dict, *, seed, bin_edges, targets_per_bin, tiny_threshold):
    """从已评价过的全图目标中分桶抽样，保持同一目标参加每个裁剪尺寸。"""
    images = {row["id"]: row for row in annotations["images"]}
    labels = {row["id"]: row for row in annotations["annotations"]}
    buckets = [[] for _ in bin_edges]
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            identity, image_id, category_id = map(int, (row["annotation_id"], row["image_id"], row["category_id"]))
            if identity in seen:
                raise ValueError(f"全图逐目标表有重复标注编号：{identity}")
            seen.add(identity)
            label = labels[identity]
            image = images[image_id]
            if (image_id, category_id) != (label["image_id"], label["category_id"]):
                raise ValueError(f"全图结果与原标注不一致：{identity}")
            equivalent = float(row["equivalent_side_px"])
            x, y, w, h = label["bbox"]
            sx, sy = effective_scales(image["width"], image["height"], 640)
            if not math.isclose(equivalent, math.sqrt(w * sx * h * sy), abs_tol=1e-8):
                raise ValueError(f"全图有效尺度与原标注不一致：{identity}")
            index = bisect_right(bin_edges, equivalent) - 1
            if index < 0:
                raise ValueError(f"有效尺度小于第一分桶边界：{identity}")
            upper = bin_edges[index + 1] if index + 1 < len(bin_edges) else None
            baseline = {
                key: float(row[key]) for key in ("width_px", "height_px", "short_side_px", "equivalent_side_px")
            }
            for prefix, column in (("work", ""), ("ap", "ap_")):
                baseline[f"{prefix}_matched"] = _read_flag(row[f"{column}matched"])
                for statistic in ("confidence", "iou"):
                    baseline[f"{prefix}_{statistic}"] = _read_number(row[f"{column}matched_{statistic}"])
            buckets[index].append(dict(
                annotation_id=identity, image_id=image_id, category_id=category_id,
                image=image["file_name"], scene_id=image["scene_id"],
                width=image["width"], height=image["height"], gt_xyxy=[x, y, x + w, y + h],
                bin_lower_px=bin_edges[index], bin_upper_px=upper, baseline=baseline,
                tiny=equivalent < tiny_threshold,
            ))
    rng = random.Random(seed)
    samples, bin_counts = [], []
    for lower, bucket in zip(bin_edges, buckets):
        bucket.sort(key=lambda row: row["annotation_id"])
        sample = rng.sample(bucket, min(len(bucket), targets_per_bin))
        samples.extend(sample)
        index = bisect_right(bin_edges, lower)
        bin_counts.append(dict(lower_px=lower, upper_px=bin_edges[index] if index < len(bin_edges) else None,
                               available=len(bucket), sampled=len(sample), shortfall=len(sample) < targets_per_bin))
    if not samples:
        raise ValueError("全图逐目标表没有可抽取目标")
    samples.sort(key=lambda row: (row["image_id"], row["annotation_id"]))
    return samples, bin_counts


def centered_crop(gt_xyxy, image_width, image_height, side):
    """尽量以目标为中心。靠边时平移窗口，图边比请求短时取整边。"""
    x1, y1, x2, y2 = gt_xyxy
    if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
        raise ValueError(f"目标框超出原图或面积无效：{gt_xyxy}")
    width, height = min(side, image_width), min(side, image_height)
    left = min(max(0, math.floor((x1 + x2 - width) / 2)), image_width - width)
    top = min(max(0, math.floor((y1 + y2 - height) / 2)), image_height - height)
    return left, top, left + width, top + height


def intersection(box, other):
    """返回两半开框重叠部分的宽和高。"""
    return (
        max(0, min(box[2], other[2]) - max(box[0], other[0])),
        max(0, min(box[3], other[3]) - max(box[1], other[1])),
    )


def box_iou(box, other):
    """交集面积除以并集面积，预测和标注均使用原图坐标。"""
    w, h = intersection(box, other)
    union = ((box[2] - box[0]) * (box[3] - box[1])
             + (other[2] - other[0]) * (other[3] - other[1]) - w * h)
    return w * h / union if union > 0 else 0.0


def record_crop(target, crop, side, predictions, *, imgsz, operating_conf, ap_conf, match_iou, ignore_integral=None):
    """评价单目标匹配并保留跨类别定位证据。传入的预测为 YOLO 裁剪局部坐标。"""
    width, height = crop[2] - crop[0], crop[3] - crop[1]
    gt = target["gt_xyxy"]
    visible_w, visible_h = intersection(gt, crop)
    visible_area = visible_w * visible_h
    full_area = (gt[2] - gt[0]) * (gt[3] - gt[1])
    sx, sy = effective_scales(width, height, imgsz)
    scaled_w, scaled_h = visible_w * sx, visible_h * sy
    target_size = dict(width_px=scaled_w, height_px=scaled_h, short_side_px=min(scaled_w, scaled_h),
                       equivalent_side_px=math.sqrt(scaled_w * scaled_h))
    detections = []
    excluded = 0
    for prediction in restore_predictions(predictions, crop):
        x1, y1, x2, y2 = prediction["xyxy"]
        if _in_ignore_region((x1, y1, x2 - x1, y2 - y1), ignore_integral):
            excluded += 1
            continue
        model_class = prediction["class_id"]
        if type(model_class) is not int or not 0 <= model_class < 10:
            raise ValueError(f"YOLO 类别编号须为 0–9：{model_class}")
        detections.append({**prediction, "class_id": model_class + 1})
    scored = [{**detection, "iou": box_iou(detection["xyxy"], gt)} for detection in detections]
    same_class = [row for row in scored if row["class_id"] == target["category_id"]]
    best_all = max(scored, key=lambda row: (row["iou"], row["confidence"]), default={})
    best_same = max(same_class, key=lambda row: (row["iou"], row["confidence"]), default={})
    matches = [row for row in same_class if row["iou"] >= match_iou]
    # 与 Ultralytics 的置信度筛选一致，精确等于阈值的预测不进入工作点。
    work = max((row for row in matches if row["confidence"] > operating_conf),
               key=lambda row: (row["confidence"], row["iou"]), default=None)
    low = max((row for row in matches if row["confidence"] > ap_conf),
              key=lambda row: (row["confidence"], row["iou"]), default=None)
    return dict(
        side=side, crop_xyxy=crop, width=width, height=height,
        target_intersection_over_gt=visible_area / full_area, target_size=target_size,
        work_matched=work is not None, ap_matched=low is not None, work_match=work, ap_match=low,
        best_same_class_iou=best_same.get("iou"), best_same_class_confidence=best_same.get("confidence"),
        best_any_iou=best_all.get("iou"), best_any_confidence=best_all.get("confidence"),
        best_any_class_id=best_all.get("class_id"), excluded_region_detections=excluded, detections=detections,
    )
