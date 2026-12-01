"""汇总离线 Oracle 中同一目标在全图与各裁剪尺寸下的配对结果。"""

from collections import Counter
from math import isfinite

import numpy as np

from .evaluation import _check_threshold, _iou, _rate
from .scale_metrics import SIZE_BINS


ORACLE_SIDES = (160, 320, 480, 640, 960)


def _flags(value):
    """拒绝把缺失的匹配状态或字符串误算为检测成功。"""
    if type(value) is not bool:
        raise ValueError(f"Oracle 匹配标记必须为布尔值：{value}")
    return value


def _hit_status(row, crop, work_conf, low_conf, iou_threshold):
    """同一裁剪各分数口径均从保存的检测框与真值原图坐标复核。"""
    left, top, right, bottom = crop["crop_xyxy"]
    if not (0 <= left < right <= row["width"] and 0 <= top < bottom <= row["height"]):
        raise ValueError(f"Oracle 裁剪框无效：{crop['crop_xyxy']}")
    correct_scores = []
    overlap_scores = []
    for detection in crop["detections"]:
        x1, y1, x2, y2 = detection["xyxy"]
        score = detection["confidence"]
        if not (left <= x1 < x2 <= right and top <= y1 < y2 <= bottom and 0 <= score <= 1):
            raise ValueError(f"Oracle 检测框或分数无效：{detection}")
        if _iou(detection["xyxy"], row["gt_xyxy"]) >= iou_threshold:
            overlap_scores.append(score)
            if detection["class_id"] == row["category_id"]:
                correct_scores.append(score)
    best_correct = max(correct_scores, default=0)
    best_overlap = max(overlap_scores, default=0)
    work = best_correct > work_conf
    low = best_correct > low_conf
    if (work, low) != (_flags(crop["work_matched"]), _flags(crop["ap_matched"])):
        raise ValueError(f"Oracle 存档的匹配状态与检测框不符：标注 {row['annotation_id']}、裁剪 {crop['side']}")
    return work, low, best_overlap > work_conf, best_overlap > low_conf


def _prepare_rows(rows, sides, work_conf, low_conf, iou_threshold):
    seen = set()
    prepared = []
    for row in rows:
        identity = row["image_id"], row["annotation_id"]
        if identity in seen:
            raise ValueError(f"Oracle 结果含重复目标：{identity}")
        seen.add(identity)
        baseline = row["baseline"]
        extent = baseline["equivalent_side_px"]
        if not isfinite(extent) or extent <= 0:
            raise ValueError(f"Oracle 目标的全图尺度无效：{extent}")
        x1, y1, x2, y2 = row["gt_xyxy"]
        if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
            raise ValueError(f"Oracle 真值坐标无效：{row['gt_xyxy']}")
        crops = {crop["side"]: crop for crop in row["crops"]}
        if set(crops) != set(sides) or len(crops) != len(row["crops"]):
            raise ValueError(f"Oracle 目标的裁剪尺寸不全或重复：{identity}")
        audit = {}
        for side in sides:
            crop = crops[side]
            coverage = crop["target_intersection_over_gt"]
            size = crop["target_size"]["equivalent_side_px"]
            if not 0 <= coverage <= 1 or not isfinite(size) or size < 0:
                raise ValueError("Oracle 裁剪的覆盖率或目标尺度无效")
            audit[side] = (_hit_status(row, crop, work_conf, low_conf, iou_threshold), coverage, size)
        prepared.append((row["image_id"], extent, _flags(baseline["work_matched"]),
                         _flags(baseline["ap_matched"]), audit))
    return prepared


def _bootstrap(stratum, resamples, seed):
    """按图聚类，有放回重采相同数量的图。相同分层的各尺寸共享抽样。"""
    populations = Counter(row[0] for row in stratum)
    images = sorted(populations)
    index = {image: offset for offset, image in enumerate(images)}
    # 单个图像聚类没有可估计的图间不确定性。
    if len(images) < 2:
        return index, None, None
    probabilities = np.full(len(images), 1 / len(images))
    weights = np.random.default_rng(seed).multinomial(len(images), probabilities, size=resamples)
    denominators = weights @ np.asarray([populations[image] for image in images])
    return index, weights, denominators


def _paired_counts(stratum, side, low, draws):
    image_index, weights, denominators = draws
    index = int(low)
    baseline_count = crop_count = gained = lost = 0
    net_by_image = np.zeros(len(image_index), dtype=int)
    for image, _, baseline_work, baseline_low, crops in stratum:
        before = baseline_low if low else baseline_work
        after = crops[side][0][index]
        baseline_count += before
        crop_count += after
        gained += after and not before
        lost += before and not after
        net_by_image[image_index[image]] += int(after) - int(before)
    count = len(stratum)
    interval = [None, None]
    if weights is not None:
        delta = (weights @ net_by_image) / denominators
        interval = [float(x) for x in np.percentile(delta, (2.5, 97.5))]
    return dict(baseline_matched=baseline_count, crop_matched=crop_count, new_matches=gained, lost_matches=lost,
                baseline_recall=_rate(baseline_count, count), crop_recall=_rate(crop_count, count),
                paired_recall_difference=_rate(gained - lost, count), ci95=interval)


def _diagnostics(stratum, side):
    crops = [row[4][side] for row in stratum]
    statuses = [result[0] for result in crops]
    coverages = [result[1] for result in crops]
    sizes = [result[2] for result in crops]
    return dict(
        work_class_agnostic_matches=sum(flags[2] for flags in statuses),
        low_class_agnostic_matches=sum(flags[3] for flags in statuses),
        work_localized_wrong_class=sum(flags[2] and not flags[0] for flags in statuses),
        low_localized_wrong_class=sum(flags[3] and not flags[1] for flags in statuses),
        low_score_only_correct_class=sum(flags[1] and not flags[0] for flags in statuses),
        full_coverage_count=sum(coverage >= 1 - 1e-9 for coverage in coverages),
        mean_coverage=float(np.mean(coverages)) if coverages else None,
        median_crop_effective_side_px=float(np.median(sizes)) if sizes else None,
    )


def _summary_of_stratum(key, selected, sides, resamples, seed, *, lower=None, upper=None):
    draws = _bootstrap(selected, resamples, seed)
    images = len(draws[0])
    return dict(key=key, lower_px=lower, upper_px=upper, target_count=len(selected),
                image_count=images, sparse_image_clusters=images < 5,
                sides=[dict(side_px=side, work=_paired_counts(selected, side, False, draws),
                            low=_paired_counts(selected, side, True, draws),
                            diagnostics=_diagnostics(selected, side))
                       for side in sides])


def summarize_oracle(rows, sides=ORACLE_SIDES, *, iou_threshold=0.5, work_conf=0.25, low_conf=0.001,
                     tiny_px=12, resamples=2000, seed=42):
    """返回全样本、七个尺度区间、重点小尺度组的配对召回与图聚类区间。"""
    _check_threshold(iou_threshold)
    sides = tuple(sides)
    if not sides or len(set(sides)) != len(sides) or any(type(x) is not int or x <= 0 for x in sides):
        raise ValueError("裁剪边长必须为不重复的正整数")
    if not 0 <= low_conf <= work_conf <= 1 or not isfinite(tiny_px) or tiny_px <= 0:
        raise ValueError("置信度或极小目标阈值无效")
    if type(resamples) is not int or resamples < 1 or type(seed) is not int or seed < 0:
        raise ValueError("Bootstrap 次数和种子无效")
    prepared = _prepare_rows(rows, sides, work_conf, low_conf, iou_threshold)

    def report(key, selected, lower=None, upper=None):
        return _summary_of_stratum(key, selected, sides, resamples, seed, lower=lower, upper=upper)

    bins = []
    for lower, upper in zip(SIZE_BINS, (*SIZE_BINS[1:], None)):
        selected = [row for row in prepared if lower <= row[1] and (upper is None or row[1] < upper)]
        bins.append(report(f"[{lower},{upper if upper is not None else 'inf'})", selected, lower, upper))
    tiny = [row for row in prepared if row[1] < tiny_px]
    equal = [row for row in prepared if row[1] == tiny_px]
    return dict(iou_threshold=iou_threshold, work_conf=work_conf, low_conf=low_conf, tiny_threshold_px=tiny_px,
                exact_threshold_count=len(equal), bootstrap_resamples=resamples, bootstrap_seed=seed,
                all=report("all", prepared), tiny=report("tiny", tiny, 0, tiny_px),
                tiny_inclusive=report("tiny_inclusive", tiny + equal, 0, tiny_px), bins=bins)
