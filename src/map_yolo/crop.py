"""使用半开区间 [x1, y1, x2, y2) 在分析图、原图和裁剪图之间转换。"""


Box = tuple[int, int, int, int]


def _expand(start, stop, limit, padding, minimum):
    """贴边时平移窗口以保留上下文，原图小于最小边长时取整边。"""
    start, stop = max(0, start - padding), min(limit, stop + padding)
    length = min(limit, max(stop - start, minimum))
    start = min(max(0, (start + stop - length) // 2), limit - length)
    return start, start + length


def map_regions(regions, analysis_shape, original_shape, *, padding, min_side) -> list[Box]:
    """左上向下取整，右下向上取整，再以原图像素添加上下文。"""
    h, w = analysis_shape[:2]
    H, W = original_shape[:2]
    mapped = []
    for x1, y1, x2, y2 in regions:
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
            raise ValueError(f"候选框超出分析图：{(x1, y1, x2, y2)}")
        left, right = _expand(x1 * W // w, (x2 * W + w - 1) // w, W, padding, min_side)
        top, bottom = _expand(y1 * H // h, (y2 * H + h - 1) // h, H, padding, min_side)
        mapped.append((left, top, right, bottom))
    return list(dict.fromkeys(mapped))


def crop_image(image, box: Box):
    """NumPy 先按行 y 再按列 x 截取高清图，返回连续内存的独立裁剪。"""
    x1, y1, x2, y2 = box
    if not (0 <= x1 < x2 <= image.shape[1] and 0 <= y1 < y2 <= image.shape[0]):
        raise ValueError(f"候选框超出原图：{box}")
    return image[y1:y2, x1:x2].copy()


def restore_predictions(predictions, box: Box):
    """先限制在裁剪框边界，再平移回原图坐标。"""
    x1, y1, x2, y2 = box
    restored = []
    for det in predictions:
        a, b, c, d = det["xyxy"]
        a, c = max(x1, x1 + a), min(x2, x1 + c)
        b, d = max(y1, y1 + b), min(y2, y1 + d)
        if a < c and b < d:
            restored.append({**det, "xyxy": [a, b, c, d]})
    return restored


def sum_area(boxes: list[Box]) -> int:
    """每次裁剪的面积相加，重叠像素可能被处理多次。"""
    return sum((x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in boxes)


def union_area(boxes: list[Box]) -> int:
    """沿所有左右边界划条带，各条带内合并重叠的纵向区间。"""
    edges = sorted({x for x1, _, x2, _ in boxes for x in (x1, x2)})
    area = 0
    for left, right in zip(edges, edges[1:]):
        intervals = sorted((y1, y2) for x1, y1, x2, y2 in boxes if x1 <= left < x2)
        stop = 0
        for y1, y2 in intervals:
            area += (right - left) * max(0, y2 - max(y1, stop))
            stop = max(stop, y2)
    return area
