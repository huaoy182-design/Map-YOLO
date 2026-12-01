"""用实际缩放后的目标尺度统计检测表现。这里的标注只供离线评价。"""

from contextlib import redirect_stdout
from io import StringIO
from math import inf, isfinite, sqrt

import numpy as np

from .evaluation import _Labels, _check_threshold, _iou, _partition_predictions, _rate
from .visdrone import effective_scales


SIZE_BINS = (0, 2, 4, 8, 16, 32, 64)
MISS_THRESHOLDS = (4, 8, 12, 16, 24, 32)
COCO_IOUS = tuple(round(0.5 + 0.05 * index, 2) for index in range(10))


def _bin_edges(bins):
    """COCO 的面积上下界都含端点。把上界移到相邻浮点数，实现左闭右开。"""
    return [[left * left, float(np.nextafter(right * right, -inf))]
            for left, right in zip(bins, bins[1:])] + [[bins[-1] ** 2, inf]]


def _xyxy(box):
    x, y, width, height = box
    return x, y, x + width, y + height


def _effective_area(box, scales):
    _, _, width, height = box
    sx, sy = scales
    return (width * sx) * (height * sy)


def _create_coco(labels, scales):
    from pycocotools.coco import COCO

    # 保留位置原值，IoU 仍在原图精度计算。只把面积填入缩放后内容的单位。
    originals = labels.coco["annotations"]
    projected = [{**row, "area": _effective_area(row["bbox"], scales[row["image_id"]])}
                 for row in originals]
    coco = COCO()
    coco.dataset = {**labels.coco, "annotations": projected}
    coco.createIndex()
    return coco


def _evaluate(coco, grouped, scales, area_ranges, iou_thresholds, max_detections, *, ap):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    predictions = []
    for (image, category), rows in grouped.items():
        for score, (left, top, right, bottom) in rows:
            predictions.append(dict(image_id=image, category_id=category,
                                    bbox=[left, top, right - left, bottom - top], score=score))
    if predictions:
        detections = coco.loadRes(predictions)
        for row in detections.anns.values():
            row["area"] = _effective_area(row["bbox"], scales[row["image_id"]])
    else:
        # 官方 loadRes 需要至少一个预测，否则自己构建有同样索引的空结果。
        detections = COCO()
        detections.dataset = dict(images=coco.dataset["images"], categories=coco.dataset["categories"],
                                  annotations=[])
        detections.createIndex()
    result = COCOeval(coco, detections, "bbox")
    result.params.maxDets = [max_detections]
    result.params.iouThrs = np.asarray(iou_thresholds)
    result.params.areaRng = area_ranges
    result.params.areaRngLbl = ["all", *(str(i) for i in range(len(area_ranges) - 1))]
    result.evaluate()
    if ap:
        result.accumulate()
    return result


def _point_stats(evaluator, area):
    targets = true_positives = false_positives = ignored_predictions = 0
    for item in evaluator.evalImgs:
        if item is None or item["aRng"] != area:
            continue
        targets += np.count_nonzero(~item["gtIgnore"].astype(bool))
        ignored = item["dtIgnore"][0].astype(bool)
        is_match = item["dtMatches"][0] > 0
        true_positives += np.count_nonzero(is_match & ~ignored)
        false_positives += np.count_nonzero(~is_match & ~ignored)
        ignored_predictions += np.count_nonzero(ignored)
    # 转回 Python 标量，让输出可以直接写进 JSON。
    targets, true_positives, false_positives, ignored_predictions = (
        int(x) for x in (targets, true_positives, false_positives, ignored_predictions)
    )
    false_negatives = targets - true_positives
    return dict(ground_truth_count=targets, true_positives=true_positives, false_positives=false_positives,
                false_negatives=false_negatives, ignored_predictions=ignored_predictions,
                precision=_rate(true_positives, true_positives + false_positives),
                recall=_rate(true_positives, targets), miss_rate=_rate(false_negatives, targets))


def _object_matches(evaluator, area, iou_threshold):
    """从 COCOeval 已确定的一对一分配找回每个真值的实际匹配分数和 IoU。"""
    threshold_index = list(evaluator.params.iouThrs).index(iou_threshold)
    hits = {}
    for item in evaluator.evalImgs:
        if item is None or item["aRng"] != area:
            continue
        flags = item["dtIgnore"][threshold_index]
        assignments = item["dtMatches"][threshold_index]
        for ignored, target_id, prediction_id in zip(flags, assignments, item["dtIds"]):
            if not ignored and target_id:
                gt = evaluator.cocoGt.anns[int(target_id)]
                prediction = evaluator.cocoDt.anns[prediction_id]
                hits[int(target_id)] = (prediction["score"], _iou(_xyxy(prediction["bbox"]), _xyxy(gt["bbox"])))
    return hits


def _ap_stats(evaluator, area_index):
    if evaluator is None:
        return dict(ap50=None, ap50_95=None)
    precisions = evaluator.eval["precision"][:, :, :, area_index, 0]
    grid = list(evaluator.params.iouThrs)

    def mean_positive(values):
        valid = values[values >= 0]
        return float(valid.mean()) if valid.size else None

    return dict(ap50=mean_positive(precisions[grid.index(0.5)]),
                ap50_95=mean_positive(precisions[[grid.index(iou) for iou in COCO_IOUS]]))


def _score_stats(values):
    scores = [value for value in values if value is not None]
    return dict(total=len(values), count=len(scores), missing=len(values) - len(scores),
                min=min(scores, default=None), median=float(np.median(scores)) if scores else None,
                max=max(scores, default=None))


def _score_distribution(rows):
    """按工作点是否匹配分组，低阈值得分缺失时只记录缺失数。"""
    hits = [row for row in rows if row["matched"]]
    misses = [row for row in rows if not row["matched"]]
    return dict(operating_matched=_score_stats([row["matched_confidence"] for row in hits]),
                ap_scores_for_operating_matched=_score_stats([row["ap_matched_confidence"] for row in hits]),
                ap_scores_for_operating_missed=_score_stats([row["ap_matched_confidence"] for row in misses]))


def _threshold_stats(rows, threshold):
    below = [row for row in rows if row["equivalent_area_px2"] < threshold**2]
    above = [row for row in rows if row["equivalent_area_px2"] >= threshold**2]
    below_gt, above_gt = len(below), len(above)
    below_matched, above_matched = sum(row["matched"] for row in below), sum(row["matched"] for row in above)
    below_missed, above_missed = below_gt - below_matched, above_gt - above_matched
    sensitivity = _rate(below_missed, below_missed + above_missed)
    specificity = _rate(above_matched, below_matched + above_matched)
    balanced = (sensitivity + specificity) / 2 if sensitivity is not None and specificity is not None else None
    return dict(threshold_px=threshold, below_gt=below_gt, above_gt=above_gt,
                below_matched=below_matched, above_matched=above_matched,
                below_missed=below_missed, above_missed=above_missed,
                below_recall=_rate(below_matched, below_gt), above_recall=_rate(above_matched, above_gt),
                miss_sensitivity=sensitivity, match_specificity=specificity, balanced_accuracy=balanced)


def analyze_scales(ground_truth, operating_predictions, ap_predictions, *, imgsz, iou_threshold=0.5,
                   max_detections=100, bins=SIZE_BINS, thresholds=MISS_THRESHOLDS):
    """返回尺寸区间、阈值统计和逐真值对象行。

    COCO 区间评价忽略其他尺寸的真值，与其匹配的预测不计成当前区间假阳性。
    阈值和置信度分布依据全尺寸工作点的一对一匹配，保证一个真值只有一个状态。
    """
    _check_threshold(iou_threshold)
    if type(imgsz) is not int or imgsz <= 0 or type(max_detections) is not int or max_detections <= 0:
        raise ValueError("imgsz 与 AP 预测上限须为正整数")
    bins = tuple(bins)
    thresholds = tuple(thresholds)
    if (not bins or bins[0] != 0 or any(not isfinite(x) for x in bins)
            or any(a >= b for a, b in zip(bins, bins[1:]))):
        raise ValueError("尺度区间左边界须从 0 严格递增")
    if any(not isfinite(value) or value <= 0 for value in thresholds):
        raise ValueError("阈值须为有限正数")
    labels = _Labels(ground_truth)
    if not labels.sizes or not labels.category_ids:
        raise ValueError("尺度评价需要图像和类别")
    scales = {key: effective_scales(width, height, imgsz) for key, (width, height) in labels.sizes.items()}
    operating, out_of_scope = _partition_predictions(labels, operating_predictions, None)
    # 工作点用实际提交的全部框。低阈值 AP 单独应用 COCO 的每图每类上限。
    work_cap = max((len(boxes) for boxes in operating.values()), default=1)
    areas = [[0, inf], *_bin_edges(bins)]
    with redirect_stdout(StringIO()):
        truth = _create_coco(labels, scales)
        work_eval = _evaluate(truth, operating, scales, areas, [iou_threshold], work_cap, ap=False)
        ap_eval = None
        ap_out_of_scope = None
        if ap_predictions is not None:
            low, ap_out_of_scope = _partition_predictions(labels, ap_predictions, None)
            ap_grid = sorted({*COCO_IOUS, iou_threshold})
            ap_eval = _evaluate(truth, low, scales, areas, ap_grid, max_detections, ap=True)
    work_matches = _object_matches(work_eval, areas[0], iou_threshold)
    ap_matches = _object_matches(ap_eval, areas[0], iou_threshold) if ap_eval is not None else {}

    objects = []
    for index, original in enumerate(ground_truth["annotations"], 1):
        annotation = truth.anns[index]
        if annotation["iscrowd"]:
            continue
        image_id = annotation["image_id"]
        sx, sy = scales[image_id]
        _, _, width, height = annotation["bbox"]
        width, height = width * sx, height * sy
        area = width * height
        score, overlap = work_matches.get(index, (None, None))
        ap_score, ap_overlap = ap_matches.get(index, (None, None))
        objects.append(dict(annotation_id=original["id"], image_id=image_id, category_id=annotation["category_id"],
                            width_px=width, height_px=height, short_side_px=min(width, height),
                            equivalent_area_px2=area, equivalent_side_px=sqrt(area),
                            matched=index in work_matches, matched_confidence=score, matched_iou=overlap,
                            ap_matched=(index in ap_matches) if ap_eval is not None else None,
                            ap_matched_confidence=ap_score, ap_matched_iou=ap_overlap))

    bins_output = []
    for index, (lower, upper) in enumerate(zip(bins, (*bins[1:], None)), 1):
        minimum, maximum = areas[index]
        bin_rows = [row for row in objects if minimum <= row["equivalent_area_px2"] <= maximum]
        bins_output.append(dict(lower_px=lower, upper_px=upper, **_point_stats(work_eval, areas[index]),
                                **_ap_stats(ap_eval, index), score_distribution=_score_distribution(bin_rows)))
    summary = dict(imgsz=imgsz, iou_threshold=iou_threshold, max_detections=max_detections,
                   image_count=len(labels.sizes), category_ids=labels.category_ids,
                   out_of_scope_predictions=out_of_scope, ap_out_of_scope_predictions=ap_out_of_scope,
                   overall=dict(**_point_stats(work_eval, areas[0]), **_ap_stats(ap_eval, 0)),
                   bins=bins_output, thresholds=[_threshold_stats(objects, value) for value in thresholds],
                   score_distribution=_score_distribution(objects))
    return summary, objects
