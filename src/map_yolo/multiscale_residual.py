"""从图像生成可消融的多尺度响应和二值掩膜，全程只使用图像像素。"""

import math
from time import perf_counter_ns

import cv2
import numpy as np

from .background import estimate_background
from .residual import compute_residual


def _analysis_shape(height, width, long_side):
    """保持宽高比例，尺寸已经足够小时保留原始像素。"""
    scale = min(long_side / max(height, width), 1)
    return max(1, round(height * scale)), max(1, round(width * scale))


def max_pool_response(response, output_shape):
    """用 floor(i * 源边长 / 目标边长) 将每轴切成无重叠块，保留各块最大值。"""
    if response.ndim != 2 or not response.size:
        raise ValueError("最大池化需要非空二维响应")
    height, width = response.shape
    out_h, out_w = output_shape
    if not (1 <= out_h <= height and 1 <= out_w <= width):
        raise ValueError("最大池化的目标尺寸须为正，且不能大于输入")
    if output_shape == response.shape:
        return response
    rows = np.arange(out_h, dtype=np.intp) * height // out_h
    cols = np.arange(out_w, dtype=np.intp) * width // out_w
    # 分两轴取最大值与在每个矩形块中取一次最大值等价。
    return np.maximum.reduceat(np.maximum.reduceat(response, cols, axis=1), rows, axis=0)


def _threshold(response, method, floor, window, offset, factor):
    if method == "fixed":
        return response > floor
    if method == "local_mad":
        selected = np.zeros(response.shape, dtype=bool)
        height, width = response.shape
        for top in range(0, height, window):
            for left in range(0, width, window):
                area = np.s_[top:top + window, left:left + window]
                block = response[area]
                center = np.median(block)
                # 使用块内同一个中位数计算每个像素的偏差，边界块按实际大小统计。
                mad = np.median(np.abs(block - center))
                selected[area] = block > max(floor, center + offset + 1.4826 * factor * mad)
        return selected

    local_window = (window, window)
    mean = cv2.blur(response, local_window, borderType=cv2.BORDER_REPLICATE)
    limit = mean + offset
    if method == "local_std":
        second_moment = cv2.blur(response * response, local_window, borderType=cv2.BORDER_REPLICATE)
        # 浮点舍入可能得到很小的负方差，开平方前截到零。
        std = np.sqrt(np.maximum(second_moment - mean * mean, 0))
        limit += factor * std
    return response > np.maximum(limit, floor)


def _validate(image, cfg):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
        raise ValueError("输入须为 uint8 BGR 图像")
    if image.shape[2] != 3 or not image.size:
        raise ValueError("输入须为非空三通道图像")
    long_side = cfg["analysis_long_side"]
    if type(long_side) is not int or long_side < 1:
        raise ValueError("analysis_long_side 须为正整数")
    kernels = cfg["kernels"]
    if (not isinstance(kernels, (list, tuple)) or not kernels
            or any(type(k) is not int or k < 3 or k % 2 == 0 for k in kernels)
            or len(kernels) != len(set(kernels))):
        raise ValueError("kernels 须为互不重复且不小于 3 的奇数")
    options = {
        "processing_order": ("downscale_first", "full_then_pool"),
        "background": ("median", "gaussian", "tophat", "blackhat", "topblackhat"),
        "color_space": ("gray", "rgb", "gradient"),
        "fusion": ("max", "mean"),
        "threshold_method": ("fixed", "local_mean", "local_std", "local_mad"),
    }
    for key, allowed in options.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{key} 可选值为 {allowed}")
    window = cfg["threshold_window"]
    if type(window) is not int or window < 3 or window % 2 == 0:
        raise ValueError("threshold_window 须为不小于 3 的奇数")
    for key in ("threshold_floor", "threshold_offset", "threshold_factor"):
        value = cfg[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} 须为非负有限数")
    if cfg["threshold_floor"] > 255:
        raise ValueError("threshold_floor 须在 [0, 255] 内")


def make_response(image, cfg):
    """返回 float32 响应、uint8 的 0/255 掩膜及分步骤毫秒数。"""
    _validate(image, cfg)
    started = perf_counter_ns()
    shape = _analysis_shape(*image.shape[:2], cfg["analysis_long_side"])
    frame = image
    if cfg["processing_order"] == "downscale_first" and shape != image.shape[:2]:
        frame = cv2.resize(image, shape[::-1], interpolation=cv2.INTER_AREA)
    resize_ns = perf_counter_ns() - started
    method = cfg["background"]
    morph_ops = {"tophat": ("open",), "blackhat": ("close",), "topblackhat": ("open", "close")}
    response = np.zeros(frame.shape[:2], dtype=np.float32)
    background_ns = residual_ns = 0
    for kernel in cfg["kernels"]:
        started = perf_counter_ns()
        if method in morph_ops:
            estimates = [
                estimate_background(frame, method="morphology", ksize=kernel, morph_operation=operation)
                for operation in morph_ops[method]
            ]
        else:
            estimates = [estimate_background(frame, method=method, ksize=kernel)]
        background_ns += perf_counter_ns() - started

        started = perf_counter_ns()
        current = compute_residual(frame, estimates[0], color_space=cfg["color_space"])
        for estimate in estimates[1:]:
            # 灰度/RGB 响应分别为相对开运算的亮差和相对闭运算的暗差。
            dark = compute_residual(frame, estimate, color_space=cfg["color_space"])
            np.maximum(current, dark, out=current)
        if cfg["fusion"] == "max":
            np.maximum(response, current, out=response)
        else:
            response += current
        residual_ns += perf_counter_ns() - started

    if cfg["fusion"] == "mean":
        started = perf_counter_ns()
        response /= len(cfg["kernels"])
        residual_ns += perf_counter_ns() - started
    if cfg["processing_order"] == "full_then_pool":
        started = perf_counter_ns()
        response = max_pool_response(response, shape)
        resize_ns += perf_counter_ns() - started
    started = perf_counter_ns()
    mask = _threshold(response, cfg["threshold_method"], cfg["threshold_floor"],
                      cfg["threshold_window"], cfg["threshold_offset"], cfg["threshold_factor"])
    mask = mask.astype(np.uint8) * 255
    threshold_ns = perf_counter_ns() - started
    times = dict(background_ms=background_ns / 1e6, residual_ms=residual_ns / 1e6,
                 threshold_ms=threshold_ns / 1e6, resize_ms=resize_ns / 1e6)
    return response, mask, times
