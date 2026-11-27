"""离线评估使用带人工标注的目标类。所有预测与候选框都使用原图像素坐标。"""

from collections import defaultdict
from contextlib import redirect_stdout
from io import StringIO
from math import isfinite


def _area(box):
    left, top, right, bottom = box
    return (right - left) * (bottom - top)


def _intersection(first, second):
    left, top, right, bottom = first
    x1, y1, x2, y2 = second
    return max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))


def _iou(first, second):
    intersection = _intersection(first, second)
    return intersection / (_area(first) + _area(second) - intersection)


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _check_threshold(value):
    if isinstance(value, bool) or not 0 < value <= 1:
        raise ValueError("覆盖率和 IoU 阈值应在 (0, 1] 内")


def _check_box(box, size):
    left, top, right, bottom = box
    width, height = size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"框超出图像边界或面积为零：{box}，图像尺寸为 {size}")


def _unique_ids(rows, key):
    ids = [row["id"] for row in rows]
    if any(type(value) is not int or value < 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{key} 的编号必须是不重复的非负整数")
    return ids


class _Labels:
    """整理 COCO 风格标注，给几何统计和 pycocotools 共用。"""

    def __init__(self, labels):
        self.images = labels["images"]
        self.categories = labels["categories"]
        _unique_ids(self.images, "images")
        self.category_ids = sorted(_unique_ids(self.categories, "categories"))
        self.sizes = {row["id"]: (row["width"], row["height"]) for row in self.images}
        if any(type(side) is not int or side <= 0 for size in self.sizes.values() for side in size):
            raise ValueError("标注图像的宽度和高度必须为正整数")
        groups = defaultdict(list)
        annotations = []
        _unique_ids(labels["annotations"], "annotations")
        for index, row in enumerate(labels["annotations"], 1):
            image_id, category_id = row["image_id"], row["category_id"]
            if image_id not in self.sizes or category_id not in self.category_ids:
                raise ValueError(f"标注 {row['id']} 的图像或类别编号不存在")
            x, y, width, height = row["bbox"]
            box = x, y, x + width, y + height
            _check_box(box, self.sizes[image_id])
            area = row.get("area", _area(box))
            if not isfinite(area) or area <= 0:
                raise ValueError(f"标注 {row['id']} 的面积无效")
            # COCOeval 仅按 iscrowd 跳过实例。将显式忽略框按 crowd 的规则处理。
            crowd = int(bool(row.get("iscrowd", 0) or row.get("ignore", 0)))
            groups[image_id, category_id].append((row["id"], box, crowd))
            # COCOeval 使用正整数编号区分「有匹配」与「无匹配」。
            annotations.append({**row, "id": index, "area": area, "iscrowd": crowd})
        self.groups = groups
        self.coco = dict(info=labels.get("info", {}), images=self.images,
                         categories=self.categories, annotations=annotations)
        eligible = [row for row in annotations if not row["iscrowd"]]
        self.metadata = dict(
            ground_truth_count=len(eligible), image_count=len(self.images), category_ids=self.category_ids,
            small_ground_truth_count=sum(row["area"] <= 32**2 for row in eligible),
        )

    def check_image_ids(self, by_image):
        if unknown := set(by_image) - self.sizes.keys():
            raise ValueError(f"评估输入含未标注的图像编号：{unknown}")


def evaluate_candidate_regions(ground_truth, candidates_by_image, *, coverage_threshold):
    """单个裁剪框覆盖真实框的比例达到阈值，该真实框才计入候选区域召回。"""
    _check_threshold(coverage_threshold)
    output = dict(coverage_threshold=coverage_threshold, covered_ground_truth_count=None, candidate_recall=None)
    if ground_truth is None:
        return dict(_unavailable_labels(), **output)

    labels = _Labels(ground_truth)
    labels.check_image_ids(candidates_by_image)
    for image_id, candidates in candidates_by_image.items():
        for candidate in candidates:
            _check_box(candidate, labels.sizes[image_id])
    covered = 0
    for (image_id, _), targets in labels.groups.items():
        candidates = candidates_by_image.get(image_id, ())
        for _, box, crowd in targets:
            if not crowd and any(_intersection(box, crop) / _area(box) >= coverage_threshold for crop in candidates):
                covered += 1
    output.update(covered_ground_truth_count=covered,
                  candidate_recall=_rate(covered, labels.metadata["ground_truth_count"]))
    return dict(labels.metadata, **output)


def _unavailable_labels():
    return dict(ground_truth_count=None, small_ground_truth_count=None, image_count=None, category_ids=None)


def _partition_predictions(labels, by_image, category_id_map):
    """只用指定目标类做评估，保留被排除预测的数量便于核查。"""
    labels.check_image_ids(by_image)
    category_id_map = category_id_map or {}
    results = defaultdict(list)
    out_of_scope = 0
    for image_id, detections in by_image.items():
        for prediction in detections:
            class_id = prediction["class_id"]
            category_id = category_id_map.get(class_id, class_id)
            if category_id not in labels.category_ids:
                out_of_scope += 1
                continue
            box, score = prediction["xyxy"], prediction["confidence"]
            _check_box(box, labels.sizes[image_id])
            if not 0 <= score <= 1:
                raise ValueError(f"预测置信度须在 [0, 1] 内：{score}")
            results[image_id, category_id].append((score, box))
    return results, out_of_scope


def _match(labels, predictions, threshold):
    """同图同类，以置信度降序为每个预测分配 IoU 最大的未匹配真值。"""
    matched = set()
    false_positives = 0
    ignored_predictions = 0
    for key, detections in predictions.items():
        objects = labels.groups[key]
        for _, box in sorted(detections, key=lambda detection: detection[0], reverse=True):
            # 若两个真值的 IoU 并列，依标注顺序保留第一个。每个常规真值只匹配一次。
            pairs = [(_iou(box, gt), ann_id) for ann_id, gt, crowd in objects
                     if not crowd and ann_id not in matched]
            overlap, ann_id = max(pairs, default=(0, None), key=lambda pair: pair[0])
            if overlap >= threshold:
                matched.add(ann_id)
            elif any(crowd and _intersection(box, gt) / _area(box) >= threshold
                     for _, gt, crowd in objects):
                ignored_predictions += 1
            else:
                false_positives += 1
    return matched, false_positives, ignored_predictions


def evaluate_recoveries(ground_truth, low_res_by_image, adaptive_by_image, *, iou_threshold, category_id_map=None):
    """恢复指低分辨率全图未匹配、但自适应结果正确匹配的同一个人工标注。"""
    _check_threshold(iou_threshold)
    output = dict(iou_threshold=iou_threshold, low_res_matched_count=None, adaptive_matched_count=None,
                  low_res_missed_count=None, recovered_count=None, recovery_rate=None,
                  lost_count=None, recovered_annotation_ids=None)
    if ground_truth is None:
        return dict(_unavailable_labels(), **output)

    labels = _Labels(ground_truth)
    low_predictions, _ = _partition_predictions(labels, low_res_by_image, category_id_map)
    adaptive_predictions, _ = _partition_predictions(labels, adaptive_by_image, category_id_map)
    low_matched, _, _ = _match(labels, low_predictions, iou_threshold)
    adaptive_matched, _, _ = _match(labels, adaptive_predictions, iou_threshold)
    missed = labels.metadata["ground_truth_count"] - len(low_matched)
    recovered = sorted(adaptive_matched - low_matched)
    output.update(low_res_matched_count=len(low_matched), adaptive_matched_count=len(adaptive_matched),
                  low_res_missed_count=missed, recovered_count=len(recovered),
                  recovery_rate=_rate(len(recovered), missed), lost_count=len(low_matched - adaptive_matched),
                  recovered_annotation_ids=recovered)
    return dict(labels.metadata, **output)


def _average_precision(labels, predictions, max_detections):
    """使用官方 COCOeval 的 101 点插值，每图每类最多保留 max_detections 个预测。"""
    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    detections = []
    for (image_id, category_id), rows in predictions.items():
        for score, (left, top, right, bottom) in rows:
            detections.append(dict(image_id=image_id, category_id=category_id,
                                   bbox=[left, top, right - left, bottom - top], score=score))
    with redirect_stdout(StringIO()):
        truth = COCO()
        truth.dataset = labels.coco
        truth.createIndex()
        # loadRes([]) 不能读取空预测，构建带同一图像和类别索引的空结果即可。
        if detections:
            result = truth.loadRes(detections)
        else:
            result = COCO()
            result.dataset = dict(images=labels.images, categories=labels.categories, annotations=[])
            result.createIndex()
        evaluator = COCOeval(truth, result, "bbox")
        evaluator.params.maxDets = [max_detections]
        evaluator.evaluate()
        evaluator.accumulate()
    # precision 的维度依次为 IoU、召回率、类别、面积区间、预测框上限。
    precision = evaluator.eval["precision"]
    all_area = evaluator.params.areaRngLbl.index("all")
    small_area = evaluator.params.areaRngLbl.index("small")
    at_50 = np.isclose(evaluator.params.iouThrs, 0.5)

    def mean_valid(values):
        values = values[values >= 0]
        return float(values.mean()) if values.size else None

    return dict(ap50=mean_valid(precision[at_50, :, :, all_area, 0]),
                ap50_95=mean_valid(precision[:, :, :, all_area, 0]),
                ap_small=mean_valid(precision[:, :, :, small_area, 0]))


def evaluate_method(ground_truth, operating_predictions, ap_predictions, *, iou_threshold,
                    max_detections=100, category_id_map=None):
    """计算固定置信度下的 P/R 和低置信度预测列表上的 COCO AP。

    输入按标注图片编号组织，预测框为 xyxy。标注中的类别编号默认与模型相同，
    若二者不同，可传入 class_id 到 category_id 的映射。仅评估标注声明的类别。
    """
    _check_threshold(iou_threshold)
    if type(max_detections) is not int or max_detections < 1:
        raise ValueError("COCO 评估允许的最大检测数应为正整数")
    output = dict(iou_threshold=iou_threshold, max_detections=max_detections,
                  predictions_count=None, out_of_scope_predictions_count=None, ignored_predictions_count=None,
                  true_positives=None, false_positives=None, false_negatives=None, precision=None, recall=None,
                  ap_predictions_count=None, ap_out_of_scope_predictions_count=None,
                  ap50=None, ap50_95=None, ap_small=None)
    if ground_truth is None:
        return dict(_unavailable_labels(), **output)

    labels = _Labels(ground_truth)
    predictions, out_of_scope = _partition_predictions(labels, operating_predictions, category_id_map)
    matched, fp, ignored = _match(labels, predictions, iou_threshold)
    tp = len(matched)
    gt_count = labels.metadata["ground_truth_count"]
    output.update(predictions_count=tp + fp + ignored, out_of_scope_predictions_count=out_of_scope,
                  ignored_predictions_count=ignored, true_positives=tp, false_positives=fp,
                  false_negatives=gt_count - tp, precision=_rate(tp, tp + fp), recall=_rate(tp, gt_count))
    if ap_predictions is not None:
        low_conf, ap_out_of_scope = _partition_predictions(labels, ap_predictions, category_id_map)
        output.update(ap_predictions_count=sum(len(rows) for rows in low_conf.values()),
                      ap_out_of_scope_predictions_count=ap_out_of_scope)
        if gt_count:
            output.update(_average_precision(labels, low_conf, max_detections))
    return dict(labels.metadata, **output)
