"""按连通域提取候选，合并相邻候选，输出可直接用于 NumPy 裁剪的坐标。"""

import cv2
import numpy as np


def _merge_adjacent(components: list[tuple[int, int, int, int, int]], merge_gap: int) -> list[list[int]]:
    """连接距离不超阈值的原组件，再为每组计算外接框和总前景面积。"""
    components.sort()
    parents = list(range(len(components)))
    sizes = [1] * len(components)

    def leader(index: int) -> int:
        """沿父节点找到所属组，同时缩短已走过的路径。"""
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for i, (_, top, right, bottom, _) in enumerate(components):
        for j in range(i + 1, len(components)):
            next_left, next_top, _, next_bottom, _ = components[j]
            # 按左边界排序后，首次水平超距时可跳过后续更靠右的候选。
            if next_left > right + merge_gap:
                break
            if next_top > bottom + merge_gap or top > next_bottom + merge_gap:
                continue
            first, second = leader(i), leader(j)
            if first != second:
                if sizes[first] < sizes[second]:
                    first, second = second, first
                parents[second] = first
                sizes[first] += sizes[second]

    groups: dict[int, list[int]] = {}
    for index, (left, top, right, bottom, area) in enumerate(components):
        group = leader(index)
        if group in groups:
            x1, y1, x2, y2, total = groups[group]
            groups[group] = [min(x1, left), min(y1, top), max(x2, right), max(y2, bottom), total + area]
        else:
            groups[group] = [left, top, right, bottom, area]
    return list(groups.values())


def select_regions(
    mask: np.ndarray,
    *,
    min_area: int = 3,
    max_area: int | None = 300,
    merge_gap: int = 0,
    max_regions: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """面积按合并前连通域的前景像素计。返回半开边界 (左, 上, 右, 下)。"""
    if not isinstance(mask, np.ndarray) or mask.dtype != np.uint8 or mask.ndim != 2 or not mask.size:
        raise ValueError("掩膜须为非空的二维 uint8 数组")
    if type(min_area) is not int or min_area < 1:
        raise ValueError("min_area 须为正整数")
    if max_area is not None and (type(max_area) is not int or max_area < min_area):
        raise ValueError("max_area 须为 null 或不小于 min_area 的整数")
    if type(merge_gap) is not int or merge_gap < 0:
        raise ValueError("merge_gap 须为非负整数")
    if max_regions is not None and (type(max_regions) is not int or max_regions < 1):
        raise ValueError("max_regions 须为 null 或正整数")

    # 算法按 8 邻域连接非零像素。第 0 行是背景，不参与候选筛选。
    stats = cv2.connectedComponentsWithStats(mask, connectivity=8)[2]
    components = []
    for left, top, width, height, area in stats[1:].tolist():
        if area >= min_area and (max_area is None or area <= max_area):
            components.append((left, top, left + width, top + height, area))
    groups = _merge_adjacent(components, merge_gap)
    # 前景像素多的区域优先。同面积按从上到下、从左到右的顺序打破平局。
    groups.sort(key=lambda box: (-box[4], box[1], box[0], box[3], box[2]))
    return [(left, top, right, bottom) for left, top, right, bottom, _ in groups[:max_regions]]
