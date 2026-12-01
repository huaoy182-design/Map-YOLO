"""VisDrone 离线评估的类别映射与忽略区处理。检测本身不读取标注。"""

from collections import defaultdict
from math import floor

import cv2
import numpy as np


# 普通 COCO80 权重不能区分 VisDrone 的 pedestrian/people，
# 也没有 van、tricycle、awning-tricycle 三个独立类别。
COCO80_TO_VISDRONE = {1: 3, 2: 4, 3: 10, 5: 9, 7: 6}
EXPECTED_COCO80_NAMES = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def validate_weight_names(names):
    """从加载后的检测器取得 names，防止用错误的类别编号评估不同权重。"""
    for class_id, expected in EXPECTED_COCO80_NAMES.items():
        actual = names[class_id] if class_id in names else None
        if actual != expected:
            raise ValueError(f"模型类别 {class_id} 应为 {expected}，实际为 {actual}")


def _by_image(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[record["image_id"]].append(record)
    return grouped


def _ignore_integral(regions, width, height):
    """用官方工具的从 1 起算、含两端约定栅格化 0 类区域，重叠像素只算一次。

    参考 VisDrone2018-DET-toolkit 的 utils/dropObjectsInIgr.m。
    """
    if not regions:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    for region in regions:
        left, top, box_width, box_height = (max(1, value) for value in region["raw_bbox"])
        mask[top - 1:top + box_height, left - 1:left + box_width] = 1
    # OpenCV 的积分图有额外的零行、零列。访问 [y, x] 包含到官方第 y 行、第 x 列。
    return cv2.integral(mask, sdepth=cv2.CV_32S)


def _in_ignore_region(box_xywh, integral):
    if integral is None:
        return False
    # MATLAB 的 round 在半整数向离零方向取整，随后每项限制为至少 1。
    left, top, width, height = (max(1, floor(value + 0.5)) for value in box_xywh)
    image_height, image_width = integral.shape[0] - 1, integral.shape[1] - 1
    left, top = min(left, image_width), min(top, image_height)
    right, bottom = min(left + width, image_width), min(top + height, image_height)
    overlap = int(integral[bottom, right]) + int(integral[top, left]) - int(
        integral[top, right]) - int(integral[bottom, left])
    return 2 * overlap >= width * height


def prepare_visdrone_evaluation(ground_truth, predictions_by_method, *, category_id_map=None):
    """返回评估用标注、重映射后的预测、排除计数。

    输入预测的格式为 {方法名: {标注图像编号: 检测列表}}。各预测的 xyxy 使用原图坐标。
    默认评估普通 COCO80 权重支持的 5 个类。自定义权重须传入模型到原始 VisDrone 的映射。
    0 类掩膜预处理沿用官方工具，后续由项目的 COCO 评价器算 AP。
    """
    mapping = COCO80_TO_VISDRONE if category_id_map is None else category_id_map
    category_ids = set(mapping.values())
    categories = [category for category in ground_truth["categories"] if category["id"] in category_ids]
    if not category_ids or {category["id"] for category in categories} != category_ids or not category_ids <= set(range(1, 11)):
        raise ValueError("类别映射须指向标注中的 VisDrone 正式类别 1–10")
    images = ground_truth["images"]
    image_ids = {image["id"] for image in images}
    if len(image_ids) != len(images):
        raise ValueError("VisDrone 标注含重复的图像编号")
    positives = _by_image(ground_truth["annotations"])
    ignored_regions = _by_image(ground_truth["ignored_regions"])
    category_ignores = _by_image(ground_truth["ignored_annotations"])
    others = _by_image(ground_truth["other_annotations"])
    for group in (positives, ignored_regions, category_ignores, others, *predictions_by_method.values()):
        if unknown := set(group) - image_ids:
            raise ValueError(f"预测或标注含未知图像编号：{sorted(unknown)}")

    annotations = []
    predictions = {method: {} for method in predictions_by_method}
    audit = dict(category_ids=sorted(category_ids), category_id_map=dict(mapping),
                 ignore_region_count=sum(len(regions) for regions in ignored_regions.values()),
                 other_annotation_count=sum(len(items) for items in others.values()),
                 excluded_category_annotations=0, excluded_region_annotations=0,
                 retained_class_ignore_annotations=0, methods={
                     method: dict(excluded_region_predictions=0, excluded_category_predictions=0)
                     for method in predictions_by_method
                 })
    for image in images:
        image_id = image["id"]
        integral = _ignore_integral(ignored_regions[image_id], image["width"], image["height"])
        sizes = (image["width"], image["height"])
        # score=0 的常规类仍保留为同类忽略框。它可以吸收同类误报。
        objects = [(row, 0) for row in positives[image_id]]
        objects.extend((row, 1) for row in category_ignores[image_id])
        for row, iscrowd in objects:
            if row["category_id"] not in category_ids:
                audit["excluded_category_annotations"] += 1
            elif _in_ignore_region(row["raw_bbox"], integral):
                audit["excluded_region_annotations"] += 1
            else:
                annotations.append({**row, "iscrowd": iscrowd})
                audit["retained_class_ignore_annotations"] += iscrowd
        for method, by_image in predictions_by_method.items():
            counts = audit["methods"][method]
            kept = []
            for detection in by_image.get(image_id, ()):
                x1, y1, x2, y2 = detection["xyxy"]
                image_width, image_height = sizes
                if not (0 <= x1 < x2 <= image_width and 0 <= y1 < y2 <= image_height):
                    raise ValueError(f"VisDrone 原图检测框越界或面积无效：{detection['xyxy']}")
                if _in_ignore_region((x1, y1, x2 - x1, y2 - y1), integral):
                    counts["excluded_region_predictions"] += 1
                elif detection["class_id"] not in mapping:
                    counts["excluded_category_predictions"] += 1
                else:
                    kept.append({**detection, "class_id": mapping[detection["class_id"]]})
            predictions[method][image_id] = kept

    coco = dict(info=ground_truth.get("info", {}), images=images,
                categories=categories, annotations=annotations)
    return coco, predictions, audit
