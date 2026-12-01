"""Task 7 的纯图像窗口对照。所有坐标为原图左闭右开 XYXY。"""

import hashlib
import random
from time import perf_counter_ns

from sahi.slicing import get_slice_bboxes

from .background import estimate_background
from .crop import map_regions
from .ranked_regions import centered_window
from .region_select import select_regions
from .residual import compute_residual, threshold_residual
from .stage2 import analysis_image


RANDOM_SEEDS = {"D42": 42, "D7": 7, "D19": 19}


def _farthest_prefix(boxes, width, height, budget):
    """先取靠近图中心的切片，随后取离已有中心集合最远的切片。"""
    # 使用两倍中心坐标，中心间欧氏距离的排序保持不变且无需浮点开方。
    centers = [(left + right, top + bottom) for left, top, right, bottom in boxes]
    remaining = list(range(len(boxes)))
    current = min(remaining, key=lambda i: (centers[i][0] - width)**2 + (centers[i][1] - height)**2)
    nearest = [float("inf")] * len(boxes)
    selected = []
    for _ in range(min(len(boxes), budget)):
        selected.append(boxes[current])
        remaining.remove(current)
        if not remaining:
            break
        x, y = centers[current]
        for index in remaining:
            other_x, other_y = centers[index]
            nearest[index] = min(nearest[index], (x - other_x)**2 + (y - other_y)**2)
        # 距离并列时，保持 SAHI 给出的行列顺序。
        current = max(remaining, key=nearest.__getitem__)
    return selected


def sahi_windows(image_shape, *, side, overlap, budget=None):
    """调用 SAHI 的真实网格生成器。无预算则返回完整原生网格。"""
    height, width = image_shape[:2]
    if not 0 <= overlap < 1:
        raise ValueError("SAHI 切片 overlap 须在 [0, 1)")
    boxes = [tuple(box) for box in get_slice_bboxes(
        image_height=height, image_width=width, slice_height=side, slice_width=side,
        overlap_height_ratio=overlap, overlap_width_ratio=overlap,
    )]
    if budget is None:
        return boxes, len(boxes)
    return _farthest_prefix(boxes, width, height, budget), len(boxes)


def random_windows(image_shape, *, side, budget, seed, image_name):
    """以合法的整数左上角为样本空间，均匀无放回采样并稳定保留预算前缀。"""
    height, width = image_shape[:2]
    crop_width, crop_height = min(side, width), min(side, height)
    columns = width - crop_width + 1
    possible = columns * (height - crop_height + 1)
    digest = hashlib.sha256(f"{seed}:{image_name}".encode("utf-8")).digest()
    generator = random.Random(int.from_bytes(digest, "big"))
    swaps = {}
    windows = []
    # 只交换抽中的下标和当前末位，避免分配全部可行坐标的列表。
    for remaining in range(possible, possible - min(budget, possible), -1):
        index = generator.randrange(remaining)
        picked = swaps.get(index, index)
        last = remaining - 1
        swaps[index] = swaps.pop(last, last)
        if index == last:
            swaps.pop(index)
        top, left = divmod(picked, columns)
        windows.append((left, top, left + crop_width, top + crop_height))
    return windows


def _timed(timing, name, function, *args, **kwargs):
    start = perf_counter_ns()
    result = function(*args, **kwargs)
    timing[name] += (perf_counter_ns() - start) / 1e6
    return result


def _centered_prefix(regions, analysis_shape, original_shape, side, budget):
    boxes = []
    seen = set()
    for region in regions:
        tight, = map_regions([region], analysis_shape, original_shape, padding=0, min_side=1)
        box = centered_window(tight, original_shape, side)
        if box in seen:
            continue
        seen.add(box)
        boxes.append(box)
        if len(boxes) == budget:
            break
    return boxes


def _stage2_windows(image, cfg, budget, side, native, timing):
    small = _timed(timing, "resize_ms", analysis_image, image, cfg["analysis_long_side"])
    estimated = _timed(timing, "background_ms", estimate_background, small, **cfg["background"])
    residual = _timed(timing, "residual_ms", compute_residual, small, estimated, **cfg["residual"])
    mask = _timed(timing, "threshold_ms", threshold_residual, residual, **cfg["threshold"])
    selection = dict(cfg["region_select"])
    if not native:
        # 同尺寸比较由共享预算决定上限。保留阶段二的筛选与排序。
        selection["max_regions"] = None
    regions = _timed(timing, "select_ms", select_regions, mask, **selection)
    timing["candidate_count"] = len(regions)
    if native:
        return _timed(timing, "select_ms", map_regions, regions, small.shape, image.shape, **cfg["crop"])[:budget]
    return _timed(timing, "select_ms", _centered_prefix, regions, small.shape, image.shape, side, budget)


def windows_for(method, image, base, profile, cfg, image_name):
    """为统一入口生成 A/B、C、D 和 E/EN 对照窗口。"""
    timing = dict(resize_ms=0.0, background_ms=0.0, residual_ms=0.0, threshold_ms=0.0,
                  select_ms=0.0, candidate_count=0)
    if method in ("A", "B"):
        return [], timing
    side, budget = cfg["crop_side"], max(cfg["budgets"])
    if type(side) is not int or side < 1 or type(budget) is not int or budget < 1:
        raise ValueError("裁剪边长与预算须为正整数")
    if method == "C":
        windows, count = _timed(timing, "select_ms", sahi_windows, image.shape,
                                side=side, overlap=cfg["overlap"], budget=budget)
        timing["candidate_count"] = count
    elif method in RANDOM_SEEDS:
        windows = _timed(timing, "select_ms", random_windows, image.shape,
                         side=side, budget=budget, seed=RANDOM_SEEDS[method], image_name=image_name)
        timing["candidate_count"] = len(windows)
    elif method in ("E", "EN"):
        windows = _stage2_windows(image, cfg["stage2"], budget, side, method == "EN", timing)
    else:
        raise ValueError(f"未知的对照窗口方法：{method}")
    return windows, timing
