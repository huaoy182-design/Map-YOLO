"""把残差候选排序并映射为可用于高清复检的窗口。输入仅包含掩码和残差。"""

import math
from bisect import bisect_right

import cv2
import numpy as np

from .crop import map_regions
from .region_select import _merge_adjacent
from .visdrone import effective_scales


def _integer(value, minimum, name):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} 须为不小于 {minimum} 的整数")


def _settings(config):
    settings = dict(min_area=3, max_area=300, merge_gap=0, ranking="area", crop_size=320,
                    scale_breaks=(6, 12), adaptive_sizes=(160, 320, 480),
                    crop_iou=None, max_regions=None, imgsz=640)
    settings.update(config)
    _integer(settings["min_area"], 1, "min_area")
    _integer(settings["imgsz"], 1, "imgsz")
    for key, minimum in (("merge_gap", 0), ("max_regions", 1), ("max_area", settings["min_area"])):
        if settings[key] is not None:
            _integer(settings[key], minimum, key)
    if settings["ranking"] not in ("area", "response"):
        raise ValueError("ranking 须为 area 或 response")
    if settings["crop_size"] == "adaptive":
        thresholds, sizes = settings["scale_breaks"], settings["adaptive_sizes"]
        if (len(sizes) != len(thresholds) + 1
                or any(not math.isfinite(x) or x <= 0 for x in thresholds)
                or list(thresholds) != sorted(set(thresholds))):
            raise ValueError("自适应边长须对应递增的正尺度分界")
        for size in sizes:
            _integer(size, 1, "adaptive_sizes")
    else:
        _integer(settings["crop_size"], 1, "crop_size")
    limit = settings["crop_iou"]
    if limit is not None and not 0 <= limit <= 1:
        raise ValueError("crop_iou 须为 0 到 1 之间的数或 null")
    return settings


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _iou(box, other):
    overlap_width = max(0, min(box[2], other[2]) - max(box[0], other[0]))
    overlap_height = max(0, min(box[3], other[3]) - max(box[1], other[1]))
    overlap = overlap_width * overlap_height
    return overlap / (_area(box) + _area(other) - overlap)


def centered_window(box, original_shape, side):
    """以紧框中心取固定边长方窗。贴边则平移，超出原图的尺寸截到图边。"""
    height, width = original_shape[:2]
    crop_width, crop_height = min(side, width), min(side, height)
    x1, y1, x2, y2 = box
    left = min(max((x1 + x2 - crop_width) // 2, 0), width - crop_width)
    top = min(max((y1 + y2 - crop_height) // 2, 0), height - crop_height)
    return left, top, left + crop_width, top + crop_height


def _rectangle_sum(integral, box):
    x1, y1, x2, y2 = box[:4]
    return integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1]


def _ranked_boxes(mask, response, settings):
    """按原连通域面积筛选，再对候选紧框统计残差并稳定排序。"""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[:, cv2.CC_STAT_AREA]
    eligible = areas >= settings["min_area"]
    if settings["max_area"] is not None:
        eligible &= areas <= settings["max_area"]
    eligible[0] = False
    boxes = [(x, y, x + width, y + height, area)
             for x, y, width, height, area in stats[eligible].tolist()]
    if settings["merge_gap"] is not None:
        boxes = _merge_adjacent(boxes, settings["merge_gap"])

    if settings["ranking"] == "response" and boxes:
        foreground = eligible[labels]
        pixel_count = cv2.integral(foreground.astype(np.uint8))
        response_sum = cv2.integral(np.where(foreground, response, 0).astype(np.float32), sdepth=cv2.CV_64F)
        ranked = [
            (box, float(_rectangle_sum(response_sum, box) / _rectangle_sum(pixel_count, box)))
            for box in boxes
        ]
    else:
        ranked = [(box, float(box[4])) for box in boxes]
    ranked.sort(key=lambda item: (-item[1], -item[0][4], item[0][1], item[0][0], item[0][3], item[0][2]))
    return ranked


def propose_regions(mask, response, original_shape, cfg):
    """返回按分数降序的原图候选，坐标统一为左闭右开。

    source_box 是由连通域估出的目标紧框，effective_px 是它在全图 YOLO
    输入中的等效边长。box 则是足以携带上下文的裁剪窗口。排序采用原组
    前景面积，或紧框内通过面积筛选的前景像素的残差均值。
    """
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("候选掩码须为非空二维 uint8 数组")
    response = np.asarray(response)
    if response.shape != mask.shape or not np.isfinite(response).all():
        raise ValueError("残差图须与掩码同形状且值有限")
    height, width = original_shape[:2]
    if min(height, width) <= 0:
        raise ValueError("原图尺寸须为正")
    settings = _settings(cfg)
    sx, sy = effective_scales(width, height, settings["imgsz"])
    proposals = []
    seen = set()
    for (x1, y1, x2, y2, area), score in _ranked_boxes(mask, response, settings):
        source_box, = map_regions([(x1, y1, x2, y2)], mask.shape, original_shape, padding=0, min_side=1)
        effective = math.sqrt(_area(source_box) * sx * sy)
        side = settings["crop_size"]
        if side == "adaptive":
            side = settings["adaptive_sizes"][bisect_right(settings["scale_breaks"], effective)]
        box = centered_window(source_box, original_shape, side)
        if box in seen:
            continue
        seen.add(box)
        if settings["crop_iou"] is not None and any(
            _iou(box, item["box"]) > settings["crop_iou"] for item in proposals
        ):
            continue
        proposals.append(dict(
            box=box, source_box=source_box, effective_px=effective, score=score,
            foreground_area=area, crop_side=side,
        ))
        if len(proposals) == settings["max_regions"]:
            break
    return proposals
