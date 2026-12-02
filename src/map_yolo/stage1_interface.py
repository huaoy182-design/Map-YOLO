"""第一级检测 → 第二级背景比对的接口。只使用图像与模型输出，不读取标注。

输出字段：
- ``detections``：原图坐标 xyxy、类别编号与名称、置信度、在网络输入上的有效边长 ``input_side``、
  在 640 参考尺度上的有效边长 ``ref_side``、分层 ``tier``（reliable / suspect）。
- ``reliable_mask``：可靠目标的并集掩码（原图分辨率，bool）。第二级可在背景比对中排除这些像素。
- ``suspect_regions``：低置信度疑似目标框，只作为软提示（例如提高第二级在该处的候选优先级），
  不进入硬排除掩码，防止遮盖附近的真实极小目标。

掩码形状：``rect``（矩形框）、``shrink``（每边内缩 s 比例）、``ellipse``（内切椭圆）、
``grabcut``（以框初始化的 GrabCut 前景分割，作为无需训练分割模型的精细掩码参照）。
"""

from __future__ import annotations

import time
import zlib
from math import sqrt

import cv2
import numpy as np

from .visdrone import CLASS_NAMES, effective_scales


def tiers(dets, reliable_conf, suspect_conf):
    s = dets[:, 4]
    return s >= reliable_conf, (s >= suspect_conf) & (s < reliable_conf)


def draw_mask(shape, boxes, kind="rect", shrink=0.1, image=None):
    h, w = shape[:2]
    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in boxes:
        if kind == "shrink":
            dx, dy = (x2 - x1) * shrink, (y2 - y1) * shrink
            x1, y1, x2, y2 = x1 + dx, y1 + dy, x2 - dx, y2 - dy
        a, b = int(np.floor(max(0, x1))), int(np.floor(max(0, y1)))
        c, d = int(np.ceil(min(w, x2))), int(np.ceil(min(h, y2)))
        if c <= a or d <= b:
            continue
        if kind in ("rect", "shrink"):
            mask[b:d, a:c] = 1
        elif kind == "ellipse":
            cv2.ellipse(mask, (((a + c) / 2, (b + d) / 2), (float(c - a), float(d - b)), 0.0), 1, -1)
        elif kind == "grabcut":
            pad = max(4, int(0.15 * max(c - a, d - b)))
            ra, rb, rc, rd = max(0, a - pad), max(0, b - pad), min(w, c + pad), min(h, d + pad)
            roi = np.ascontiguousarray(image[rb:rd, ra:rc])
            gm = np.zeros(roi.shape[:2], np.uint8)
            bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
            rect = (a - ra, b - rb, max(1, c - a), max(1, d - b))
            try:
                cv2.grabCut(roi, gm, rect, bg, fg, 2, cv2.GC_INIT_WITH_RECT)
                sub = np.isin(gm, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
            except cv2.error:
                sub = np.zeros_like(gm)
                sub[rect[1]:rect[1] + rect[3], rect[0]:rect[0] + rect[2]] = 1
            mask[rb:rd, ra:rc] |= sub
        else:
            raise ValueError(kind)
    return mask.astype(bool)


def rle(mask):
    """紧凑编码：zlib 压缩的打包位图，第二级可直接解码。"""
    return dict(shape=list(mask.shape), packbits_zlib=zlib.compress(np.packbits(mask).tobytes()).hex())


def build_output(dets, image_shape, imgsz, *, reliable_conf, suspect_conf, mask_kind="rect", shrink=0.1,
                 image=None, encode=False):
    h, w = image_shape[:2]
    ix, iy = effective_scales(w, h, imgsz)
    rx, ry = effective_scales(w, h, 640)
    rel, sus = tiers(dets, reliable_conf, suspect_conf)
    t0 = time.perf_counter()
    mask = draw_mask(image_shape, dets[rel, :4], mask_kind, shrink, image)
    mask_ms = (time.perf_counter() - t0) * 1e3
    rows = []
    for d, r, s in zip(dets, rel, sus):
        if not (r or s):
            continue
        bw, bh = float(d[2] - d[0]), float(d[3] - d[1])
        rows.append(dict(xyxy=[float(v) for v in d[:4]], class_id=int(d[5]), class_name=CLASS_NAMES[int(d[5])],
                         confidence=float(d[4]), input_side=sqrt(bw * ix * bh * iy), ref_side=sqrt(bw * rx * bh * ry),
                         tier="reliable" if r else "suspect"))
    out = dict(image_shape=[h, w], imgsz=imgsz, reliable_conf=reliable_conf, suspect_conf=suspect_conf,
               mask_kind=mask_kind, detections=[x for x in rows if x["tier"] == "reliable"],
               suspect_regions=[x for x in rows if x["tier"] == "suspect"], mask_ms=mask_ms)
    out["reliable_mask"] = rle(mask) if encode else mask
    return out


def coverage(mask, box):
    x1, y1, x2, y2 = box
    a, b, c, d = int(np.floor(x1)), int(np.floor(y1)), int(np.ceil(x2)), int(np.ceil(y2))
    sub = mask[max(0, b):d, max(0, a):c]
    return float(sub.mean()) if sub.size else 0.0
