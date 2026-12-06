"""像素重采样、异常特征池化与只读像素的候选窗口。"""

from time import perf_counter

import cv2
import numpy as np

from .ranked_regions import centered_window


RGB_METHODS = dict(nearest=cv2.INTER_NEAREST, linear=cv2.INTER_LINEAR, cubic=cv2.INTER_CUBIC,
                   area=cv2.INTER_AREA, gaussian=cv2.INTER_LINEAR)
FEATURE_METHODS = ("max", "average", "topk", "maxmin")


def resized_shape(shape, longest):
    """只缩小不放大，保留宽高比。后续使用舍入后的两个真实比例做回映。"""
    h, w = shape[:2]
    scale = min(1, longest / max(h, w)) if longest else 1
    return max(1, round(h * scale)), max(1, round(w * scale))


def resize_rgb(image, longest, method):
    h, w = resized_shape(image.shape, longest)
    if (h, w) == image.shape[:2]:
        return image
    if method == "gaussian":
        sy, sx = image.shape[0] / h, image.shape[1] / w
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=.5 * sx, sigmaY=.5 * sy)
    return cv2.resize(image, (w, h), interpolation=RGB_METHODS[method])


def _edges(length, count):
    return np.arange(count + 1, dtype=np.int64) * length // count


def pool_feature(array, shape, method, k=3):
    """整数边界的不重叠池化。Top-K 对不足 K 个像素的单元求全体均值。"""
    h, w = shape
    if not (0 < h <= array.shape[0] and 0 < w <= array.shape[1]):
        raise ValueError("池化目标尺寸必须在原特征图内")
    if method not in FEATURE_METHODS or k <= 0:
        raise ValueError("无效池化模式或 K")
    ys, xs = _edges(array.shape[0], h), _edges(array.shape[1], w)
    if method == "average":
        totals = np.add.reduceat(np.add.reduceat(array, xs[:-1], axis=1, dtype=np.float32),
                                ys[:-1], axis=0, dtype=np.float32)
        return (totals / (np.diff(ys)[:, None] * np.diff(xs))).astype(np.float32)
    if method in ("max", "maxmin"):
        high = np.maximum.reduceat(np.maximum.reduceat(array, xs[:-1], axis=1), ys[:-1], axis=0)
        if method == "max":
            return high
        low = np.minimum.reduceat(np.minimum.reduceat(array, xs[:-1], axis=1), ys[:-1], axis=0)
        return high - low

    # 分条带建立块内索引，避免对高清整图同时分配所有块的堆栈。
    out = np.empty((h, w), np.float32)
    dx = np.arange(np.diff(xs).max())
    dy = np.arange(np.diff(ys).max())
    ix = np.minimum(xs[:-1, None] + dx, array.shape[1] - 1)
    valid_x = dx < np.diff(xs)[:, None]
    for begin in range(0, h, 32):
        end = min(h, begin + 32)
        iy = np.minimum(ys[begin:end, None] + dy, array.shape[0] - 1)
        valid_y = dy < np.diff(ys)[begin:end, None]
        samples = array[iy[:, None, :, None], ix[None, :, None, :]].astype(np.float32)
        valid = valid_y[:, None, :, None] & valid_x[None, :, None, :]
        blocks = np.where(valid, samples, -np.inf).reshape(end - begin, w, -1)
        n = min(k, blocks.shape[-1])
        top = np.partition(blocks, -n, axis=-1)[..., -n:]
        finite = np.isfinite(top)
        out[begin:end] = np.where(finite, top, 0).sum(-1) / finite.sum(-1)
    return out


def make_response(image, method, longest, kernel=7, k=3):
    """先缩彩色图再做残差，或先提原图残差再池化。局部极差作用于原图灰度。"""
    t0 = perf_counter()
    rgb = resize_rgb(image, longest, method) if method in RGB_METHODS else image
    t1 = perf_counter()
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (kernel, kernel), 0) if method != "maxmin" else None
    t2 = perf_counter()
    residual = cv2.absdiff(gray, bg) if bg is not None else gray
    t3 = perf_counter()
    if method in FEATURE_METHODS:
        residual = pool_feature(residual, resized_shape(image.shape, longest), method, k)
    t4 = perf_counter()
    return residual, dict(resize_ms=1000 * (t1 - t0), background_ms=1000 * (t2 - t1),
                          residual_ms=1000 * (t3 - t2), pooling_ms=1000 * (t4 - t3))


def window_iou(a, b):
    shared = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def select_windows(response, image_shape, *, limit, side, cell, suppress_iou, soft_mask=None, mask_factor=.5):
    """每个粗网格格取真实异常峰。回映峰值中心，再在原图取固定窗口。"""
    h, w = image_shape[:2]
    rh, rw = response.shape
    scores = np.asarray(response, dtype=np.float32)
    if soft_mask is not None:
        compressed = cv2.resize(soft_mask.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
        scores = np.where(compressed, scores * mask_factor, scores)
    ys, xs = _edges(rh, min(rh, max(1, h // cell))), _edges(rw, min(rw, max(1, w // cell)))
    grid = np.maximum.reduceat(np.maximum.reduceat(scores, xs[:-1], axis=1), ys[:-1], axis=0)
    order = np.argsort(-grid.ravel(), kind="stable")
    selected = []
    for index in order:
        iy, ix = divmod(int(index), grid.shape[1])
        if grid[iy, ix] <= 0 or len(selected) >= limit:
            break
        tile = scores[ys[iy]:ys[iy + 1], xs[ix]:xs[ix + 1]]
        y, x = np.unravel_index(tile.argmax(), tile.shape)
        x = min(w - 1, int((xs[ix] + x + .5) * w / rw))
        y = min(h - 1, int((ys[iy] + y + .5) * h / rh))
        win = centered_window((x, y, x, y), image_shape, side)
        if all(window_iou(win, old) <= suppress_iou for old in selected):
            selected.append(win)
    return selected, int(np.count_nonzero(grid > 0))
