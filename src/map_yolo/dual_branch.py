"""用全图预测筛选复检区域，再追加不重复的裁剪预测。此处只使用推理结果。"""

from collections import defaultdict
from math import isfinite
from numbers import Integral, Real


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} 须为有限数")
    return value


def _ratio(value, name, *, positive=False):
    if not 0 <= _finite(value, name) <= 1 or (positive and value == 0):
        interval = "(0, 1]" if positive else "[0, 1]"
        raise ValueError(f"{name} 须在 {interval}")


def _limit(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} 须为非负整数")


def _checked_box(box):
    if len(box) != 4 or any(_finite(value, "坐标") < 0 for value in box):
        raise ValueError("原图框须为四个非负的 XYXY 坐标")
    left, top, right, bottom = box
    if right <= left or bottom <= top:
        raise ValueError("原图框须有正面积")
    return box


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(box, other):
    width = max(0, min(box[2], other[2]) - max(box[0], other[0]))
    height = max(0, min(box[3], other[3]) - max(box[1], other[1]))
    return width * height


def prioritize(proposals, base, *, tiny_px, reliable_conf, coverage, budget, prefer_tiny=True):
    """选出未被可靠全图框覆盖的候选。尺度小于阈值的候选优先。

    使用一个预测框与候选紧框的交集面积除以候选面积判定已覆盖。
    置信度和覆盖比达到各自阈值时跳过该候选。两组内部按候选分数
    降序排列，同分保持输入顺序。关闭尺度优先时统一按分数排列。
    """
    if _finite(tiny_px, "tiny_px") <= 0:
        raise ValueError("tiny_px 须为正数")
    _ratio(reliable_conf, "reliable_conf")
    _ratio(coverage, "coverage", positive=True)
    _limit(budget, "budget")
    if budget == 0:
        return []

    reliable_boxes = []
    for detection in base:
        confidence = detection["confidence"]
        _ratio(confidence, "预测置信度")
        if confidence >= reliable_conf:
            reliable_boxes.append(_checked_box(detection["xyxy"]))

    ranked = []
    for proposal in proposals:
        size = _finite(proposal["effective_px"], "effective_px")
        if size <= 0:
            raise ValueError("effective_px 须为正数")
        score = _finite(proposal["score"], "候选分数")
        box = _checked_box(proposal["source_box"])
        ranked.append((prefer_tiny and size >= tiny_px, -score, box, proposal))
    ranked.sort(key=lambda item: item[:2])

    chosen = []
    for _, _, box, proposal in ranked:
        covered_area = _area(box) * coverage
        if any(_intersection(box, other) >= covered_area for other in reliable_boxes):
            continue
        chosen.append(proposal)
        if len(chosen) == budget:
            break
    return chosen


def _detection_key(detection):
    category = detection["class_id"]
    if isinstance(category, bool) or not isinstance(category, Integral) or category < 0:
        raise ValueError("class_id 须为非负整数")
    _ratio(detection["confidence"], "预测置信度")
    return category, _checked_box(detection["xyxy"])


def fuse_preserving(base, recovered, *, iou_threshold, max_det):
    """保留全图列表的每个元素和顺序，拒绝同类 IoU 达到阈值的新增框。

    裁剪结果按置信度稳定降序处理。每个新增框与同类的全图框及已经
    接收的裁剪框比较，IoU 达到阈值即视为重复。配额只限制新增结果。
    """
    _ratio(iou_threshold, "iou_threshold", positive=True)
    _limit(max_det, "max_det")
    result = list(base)
    boxes_by_class = defaultdict(list)
    for detection in result:
        category, box = _detection_key(detection)
        boxes_by_class[category].append((box, _area(box)))

    if len(result) >= max_det:
        return result
    ranked = [(_detection_key(detection), detection) for detection in recovered]
    ranked.sort(key=lambda entry: -entry[1]["confidence"])
    for (category, box), detection in ranked:
        area = _area(box)
        duplicates = False
        for other, other_area in boxes_by_class[category]:
            overlap = _intersection(box, other)
            if overlap >= iou_threshold * (area + other_area - overlap):
                duplicates = True
                break
        if duplicates:
            continue
        result.append(detection)
        boxes_by_class[category].append((box, area))
        if len(result) == max_det:
            break
    return result
