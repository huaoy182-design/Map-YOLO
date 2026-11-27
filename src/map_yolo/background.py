"""从一幅图估计平滑背景，供残差候选生成使用。"""

import math

import cv2
import numpy as np


def estimate_background(
    image: np.ndarray,
    *,
    method: str = "median",
    ksize: int = 15,
    gaussian_sigma: float = 0.0,
    morph_operation: str = "open",
) -> np.ndarray:
    """返回尺寸相同的 uint8 BGR 背景。窗口边长以原图像素计。"""
    if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
            or image.ndim != 3 or image.shape[2] != 3 or not image.size):
        raise ValueError("背景输入须为非空的三通道 uint8 BGR 图像")
    if type(ksize) is not int or ksize < 3 or ksize % 2 == 0:
        raise ValueError("背景窗口 ksize 须为不小于 3 的奇数")
    if type(gaussian_sigma) not in (int, float) or not math.isfinite(gaussian_sigma) or gaussian_sigma < 0:
        raise ValueError("gaussian_sigma 须为非负有限数")
    if morph_operation not in ("open", "close"):
        raise ValueError("morph_operation 须为 open 或 close")

    if method == "gaussian":
        # sigma 为 0 时由 OpenCV 根据窗口大小计算，使默认参数容易复现。
        return cv2.GaussianBlur(image, (ksize, ksize), sigmaX=gaussian_sigma)
    if method == "median":
        return cv2.medianBlur(image, ksize)
    if method == "morphology":
        # 开运算消除孤立亮斑，闭运算填补孤立暗斑。椭圆窗口近似各向同性。
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        operation = cv2.MORPH_OPEN if morph_operation == "open" else cv2.MORPH_CLOSE
        return cv2.morphologyEx(image, operation, kernel)
    raise ValueError("背景 method 须为 gaussian、median 或 morphology")
