"""比较输入与背景，将差异较大的像素转换成二值前景掩膜。"""

import math

import cv2
import numpy as np


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    """用 Sobel 求两方向梯度，再把梯度幅值缩放到像素强度范围。"""
    # 3×3 Sobel 每个方向的最大绝对响应为 4×255，两方向合成后以 4√2 为上界系数。
    scale = 1 / (4 * math.sqrt(2))
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3, scale=scale)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3, scale=scale)
    return cv2.magnitude(gx, gy)


def compute_residual(image: np.ndarray, background: np.ndarray, *, color_space: str = "gray") -> np.ndarray:
    """返回 [0, 255] 的 float32 二维残差图，输入为同尺寸 BGR 图。"""
    for frame in (image, background):
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8
                or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size):
            raise ValueError("残差输入须为非空的三通道 uint8 BGR 图像")
    if image.shape != background.shape:
        raise ValueError("图像与背景须具有相同尺寸")

    if color_space == "rgb":
        # 取三通道最大绝对差。置换通道顺序不会改变最大值。
        return cv2.absdiff(image, background).max(axis=2).astype(np.float32)
    if color_space not in ("gray", "gradient"):
        raise ValueError("color_space 须为 gray、rgb 或 gradient")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_background = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    if color_space == "gray":
        return cv2.absdiff(gray, gray_background).astype(np.float32)
    gradients = cv2.absdiff(_gradient_magnitude(gray), _gradient_magnitude(gray_background))
    return np.minimum(gradients, np.float32(255))


def threshold_residual(
    residual: np.ndarray,
    *,
    method: str = "fixed",
    threshold: float = 20.0,
    adaptive_block_size: int = 31,
    adaptive_offset: float = 5.0,
) -> np.ndarray:
    """如差异严格大于固定阈值或局部均值加偏移，则掩膜像素为 255。"""
    if not isinstance(residual, np.ndarray) or residual.ndim != 2 or not residual.size:
        raise ValueError("阈值分割输入须为非空的二维残差图")
    values = residual.astype(np.float32, copy=False)
    if not 0 <= values.min() <= values.max() <= 255:
        raise ValueError("残差图数值须在 [0, 255] 内")
    for value in (threshold, adaptive_offset):
        if type(value) not in (int, float) or not 0 <= value <= 255:
            raise ValueError("threshold 与 adaptive_offset 须在 [0, 255] 内")
    if type(adaptive_block_size) is not int or adaptive_block_size < 3 or adaptive_block_size % 2 == 0:
        raise ValueError("adaptive_block_size 须为不小于 3 的奇数")

    if method == "fixed":
        exceeds_threshold = values > threshold
    elif method == "adaptive":
        # 使用浮点局部均值和复制边界。正偏移避免把平坦区域整体选作前景。
        window = (adaptive_block_size, adaptive_block_size)
        local_mean = cv2.blur(values, window, borderType=cv2.BORDER_REPLICATE)
        exceeds_threshold = values > local_mean + adaptive_offset
    else:
        raise ValueError("阈值 method 须为 fixed 或 adaptive")
    return exceeds_threshold.astype(np.uint8) * 255
