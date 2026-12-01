"""复杂环境扰动：低光照、阴影、雾霾、运动模糊、噪声、低对比度、部分遮挡。

同一组函数用于训练增强（随机强度）和评价扰动（固定强度、按图像编号固定种子）。
评价强度取训练采样区间的上沿附近，并对遮挡使用不同于训练的生成方式（训练：随机矩形；
评价：落在真值框一侧的灰块），以降低“训练即测试分布”的偏差。所有输入输出均为 BGR uint8。
"""

from __future__ import annotations

import cv2
import numpy as np

KINDS = ("lowlight", "shadow", "haze", "motion_blur", "noise", "low_contrast", "occlusion")


def _u8(x):
    return np.clip(x, 0, 255).astype(np.uint8)


def lowlight(img, rng, s):
    """伽马压暗加亮度缩放与读出噪声。s∈[0,1] 越大越暗。"""
    gamma = 1.5 + 2.0 * s
    gain = 0.75 - 0.45 * s
    x = (img.astype(np.float32) / 255.0) ** gamma * gain * 255
    x += rng.normal(0, 2 + 6 * s, img.shape)
    return _u8(x)


def shadow(img, rng, s):
    """随机多边形阴影，软边，亮度乘 0.65→0.3。"""
    h, w = img.shape[:2]
    mask = np.zeros((h, w), np.float32)
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.15, 0.45) * max(h, w)
        k = int(rng.integers(3, 7))
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        rad = r * rng.uniform(0.5, 1.0, k)
        pts = np.stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)], 1).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1.0)
    k = max(3, int(0.02 * max(h, w)) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    factor = 1 - (0.35 + 0.35 * s) * mask
    return _u8(img.astype(np.float32) * factor[..., None])


def haze(img, rng, s):
    """大气散射模型 I = J·t + A(1-t)，透射率随图像纵向（远处在上）衰减。"""
    h, w = img.shape[:2]
    beta = 0.6 + 2.0 * s
    a = rng.uniform(0.75, 0.95) * 255
    depth = np.linspace(1.0, 0.3, h, dtype=np.float32)[:, None] * np.ones((1, w), np.float32)
    t = np.exp(-beta * depth)[..., None]
    return _u8(img.astype(np.float32) * t + a * (1 - t))


def motion_blur(img, rng, s):
    """线性运动模糊，长度随原图尺寸缩放（1360 宽时约 5→21 px）。"""
    length = max(3, int((5 + 16 * s) * max(img.shape[:2]) / 1360))
    angle = rng.uniform(0, 180)
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1
    m = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1)
    k = cv2.warpAffine(k, m, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def noise(img, rng, s):
    """高斯噪声 σ=6→30（8 位灰度）。"""
    return _u8(img.astype(np.float32) + rng.normal(0, 6 + 24 * s, img.shape))


def low_contrast(img, rng, s):
    """向全局均值收缩，保留 0.55→0.2 的对比度。"""
    alpha = 0.55 - 0.35 * s
    mean = img.reshape(-1, 3).mean(0)
    return _u8(img.astype(np.float32) * alpha + mean * (1 - alpha))


def occlusion_random(img, rng, s, n=None):
    """训练用：随机灰色/噪声矩形（尺寸为图像短边的 2%–8%）。"""
    out = img.copy()
    h, w = img.shape[:2]
    for _ in range(n or int(rng.integers(5, 25))):
        side = int(rng.uniform(0.02, 0.08) * min(h, w))
        x, y = int(rng.uniform(0, w - side)), int(rng.uniform(0, h - side))
        out[y:y + side, x:x + side] = rng.integers(40, 200, 3)
    return out


def occlusion_boxes(img, rng, s, boxes):
    """评价用：对一半真值框，从随机一侧覆盖 25%→50% 的宽或高（部分遮挡，目标仍可见）。"""
    out = img.copy()
    frac = 0.25 + 0.25 * s
    for x1, y1, x2, y2 in boxes:
        if rng.random() < 0.5:
            continue
        x1, y1, x2, y2 = int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2))
        bw, bh = x2 - x1, y2 - y1
        side = int(rng.integers(0, 4))
        color = rng.integers(60, 180, 3)
        if side == 0:
            out[y1:y2, x1:x1 + max(1, int(bw * frac))] = color
        elif side == 1:
            out[y1:y2, x2 - max(1, int(bw * frac)):x2] = color
        elif side == 2:
            out[y1:y1 + max(1, int(bh * frac)), x1:x2] = color
        else:
            out[y2 - max(1, int(bh * frac)):y2, x1:x2] = color
    return out


FUNCS = dict(lowlight=lowlight, shadow=shadow, haze=haze, motion_blur=motion_blur, noise=noise,
             low_contrast=low_contrast)


def corrupt_eval(img, kind, image_id, severity=0.8, boxes=None):
    """评价扰动：强度固定，随机源只由 (kind, image_id) 决定，可复现。"""
    rng = np.random.default_rng([KINDS.index(kind), int(image_id) & 0xFFFFFFFF, 2026])
    if kind == "occlusion":
        return occlusion_boxes(img, rng, severity, boxes if boxes is not None else [])
    return FUNCS[kind](img, rng, severity)


class EnvAugment:
    """Ultralytics 训练变换：以概率 p 施加一种扰动，强度 s~U(0,1)。标签不变。"""

    def __init__(self, p=0.5, kinds=KINDS):
        self.p, self.kinds = p, tuple(kinds)

    def __call__(self, labels):
        # 随机源取自全局 np.random：Ultralytics 已按 worker 设定种子，各 worker 序列不同且可复现。
        rng = np.random.default_rng(np.random.randint(0, 2**31 - 1))
        if rng.random() >= self.p:
            return labels
        kind = self.kinds[int(rng.integers(len(self.kinds)))]
        s = float(rng.random())
        img = labels["img"]
        labels["img"] = occlusion_random(img, rng, s) if kind == "occlusion" else FUNCS[kind](img, rng, s)
        return labels
