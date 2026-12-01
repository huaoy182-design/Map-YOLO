"""第四阶段第一级检测器：低分辨率全图推理与多种后处理。

推理只使用图像像素和模型输出。预处理与 Ultralytics 预测接口一致（最小填充 LetterBox、BGR→RGB、/255），
标准 NMS 直接调用 Ultralytics 的 non_max_suppression，因此 `nms` 模式与 YOLO.predict 结果一致
（见 tests/test_stage4.py 与 runs/stage4/checks）。其余模式在同一原始输出上替换后处理：

- ``nms``：一对多头 + 同类 NMS（第三阶段口径）。
- ``agnostic``：一对多头 + 类别无关 NMS，每个空间位置只保留一个框。
- ``soft``：一对多头 + Gaussian Soft-NMS（Bodla et al., ICCV 2017，s_i ← s_i·exp(-IoU²/σ)）。
- ``objectness``：类别无关前景分数 1-∏(1-p_c) 加类别无关 NMS，类别取最大概率类。
- ``e2e``：YOLO26 一对一头（NMS-free），取 top-k。
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
import torchvision  # noqa: F401  Ultralytics 只在 torchvision 已导入时调用其 C++ NMS，否则退回逐框 Python 循环（结果相同、慢数十倍）

MODES = ("nms", "agnostic", "soft", "objectness", "e2e")


@dataclass
class Prepared:
    tensor: torch.Tensor
    shape: tuple[int, int]      # 原图 (h, w)
    input_shape: tuple[int, int]  # 网络输入 (h, w)


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Stage1Detector:
    """持有一个已融合的 DetectionModel，在给定输入尺寸上返回原图坐标的检测。"""

    def __init__(self, weights, imgsz: int, device: str = "cuda:0", half: bool = False, e2e: bool = False):
        from ultralytics import YOLO
        from ultralytics.data.augment import LetterBox

        self.device = torch.device(device)
        yolo = YOLO(str(weights), task="detect")
        self.names = dict(yolo.names)
        model = yolo.model.to(self.device).float()
        # Detect.fuse() 删除未使用的分支，所以一对一（NMS-free）推理必须在融合前选定。
        model.model[-1].end2end = bool(e2e)
        self.model = model.fuse(verbose=False).eval()
        self.e2e = bool(e2e)
        if half:
            self.model.half()
        self.half = half
        self.head = self.model.model[-1]
        self.nc = self.head.nc
        self.stride = int(self.model.stride.max())
        self.imgsz = imgsz
        self.letterbox = LetterBox((imgsz, imgsz), auto=True, stride=self.stride)

    def prepare(self, image: np.ndarray) -> Prepared:
        boxed = self.letterbox(image=image)
        t = torch.from_numpy(boxed).to(self.device).permute(2, 0, 1).unsqueeze(0).flip(1)
        t = (t.half() if self.half else t.float()).div_(255)
        return Prepared(t, image.shape[:2], boxed.shape[:2])

    @torch.inference_mode()
    def raw(self, prepared: Prepared, max_det: int = 300):
        """返回解码后的原始输出。一对多为 (1, 4+nc, A) 的 xywh+sigmoid；一对一为 (1, k, 6) 的 xyxy,score,cls。"""
        if self.e2e:
            self.head.max_det = max_det
        out = self.model(prepared.tensor)
        return out[0] if isinstance(out, (tuple, list)) else out

    @torch.inference_mode()
    def detect(self, image: np.ndarray, *, mode="nms", conf=0.001, iou=0.7, max_det=1000,
               sigma=0.5, timing: dict | None = None):
        """返回 (N,6) numpy：x1,y1,x2,y2,score,class，原图像素坐标。"""
        from ultralytics.utils import nms as unms
        from ultralytics.utils.ops import scale_boxes

        if mode not in MODES or (mode == "e2e") != self.e2e:
            raise ValueError(f"模式 {mode} 与检测器分支（e2e={self.e2e}）不符")
        t0 = time.perf_counter()
        prepared = self.prepare(image)
        _sync(self.device)
        t1 = time.perf_counter()
        raw = self.raw(prepared, max_det=max_det)
        _sync(self.device)
        t2 = time.perf_counter()
        if mode == "e2e":
            det = raw[0]
            det = det[det[:, 4] >= conf]
        elif mode in ("nms", "agnostic"):
            det = unms.non_max_suppression(raw, conf, iou, None, mode == "agnostic", max_det=max_det, nc=0,
                                         max_time_img=1e3)[0]  # 关闭 Ultralytics 的 NMS 超时截断
        else:
            det = _custom_postprocess(raw[0], mode, conf, iou, max_det, sigma)
        det = det.float().clone()
        det[:, :4] = scale_boxes(prepared.input_shape, det[:, :4], prepared.shape)
        out = det[:, :6].cpu().numpy()
        t3 = time.perf_counter()
        if timing is not None:
            timing.update(preprocess_ms=(t1 - t0) * 1e3, model_ms=(t2 - t1) * 1e3, postprocess_ms=(t3 - t2) * 1e3)
        keep = (out[:, 2] > out[:, 0]) & (out[:, 3] > out[:, 1])
        return out[keep]


def _xywh2xyxy(b):
    out = b.clone()
    out[:, 0] = b[:, 0] - b[:, 2] / 2
    out[:, 1] = b[:, 1] - b[:, 3] / 2
    out[:, 2] = b[:, 0] + b[:, 2] / 2
    out[:, 3] = b[:, 1] + b[:, 3] / 2
    return out


def _custom_postprocess(raw, mode, conf, iou, max_det, sigma, pre_k=3000):
    """raw: (4+nc, A)。返回 (N,6) xyxy,score,cls（输入坐标）。"""
    import torchvision

    boxes = _xywh2xyxy(raw[:4].T)
    probs = raw[4:].T
    best, cls = probs.max(1)
    if mode == "objectness":
        score = 1 - torch.prod(1 - probs.clamp(0, 1), dim=1)
    else:
        score = best
    keep = score >= conf
    boxes, score, cls = boxes[keep], score[keep], cls[keep]
    if score.numel() > pre_k:
        top = score.topk(pre_k).indices
        boxes, score, cls = boxes[top], score[top], cls[top]
    if mode == "objectness":
        idx = torchvision.ops.nms(boxes, score, iou)[:max_det]
        return torch.cat([boxes[idx], score[idx, None], cls[idx, None].float()], 1)
    # soft：同类 Gaussian Soft-NMS，用坐标偏移把不同类别分开（与 Ultralytics 同类 NMS 的做法一致）。
    offset = cls[:, None].float() * 7680
    s, order = soft_nms(boxes + offset, score, sigma=sigma, score_thr=conf)
    order, s = order[:max_det], s[:max_det]
    return torch.cat([boxes[order], s[:, None], cls[order, None].float()], 1)


def soft_nms(boxes: torch.Tensor, scores: torch.Tensor, *, sigma=0.5, score_thr=0.001):
    """精确的 Gaussian Soft-NMS。返回按选择顺序的 (衰减后分数, 原索引)。复杂度 O(N²)。"""
    device = scores.device
    b = boxes.detach().cpu().double().numpy()
    s = scores.detach().cpu().double().numpy().copy()
    n = s.size
    if n == 0:
        return scores[:0], torch.zeros(0, dtype=torch.long, device=device)
    areas = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    alive = np.arange(n)
    picked, picked_s = [], []
    # 每次取当前最高分，衰减其余存活框；低于阈值的框淘汰。
    while alive.size:
        j = int(np.argmax(s[alive]))
        m = alive[j]
        if s[m] < score_thr:
            break
        picked.append(m)
        picked_s.append(s[m])
        alive = np.delete(alive, j)
        if not alive.size:
            break
        xx1 = np.maximum(b[m, 0], b[alive, 0])
        yy1 = np.maximum(b[m, 1], b[alive, 1])
        xx2 = np.minimum(b[m, 2], b[alive, 2])
        yy2 = np.minimum(b[m, 3], b[alive, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        ov = inter / (areas[m] + areas[alive] - inter)
        s[alive] *= np.exp(-(ov ** 2) / sigma)
        alive = alive[s[alive] >= score_thr]
    return (torch.tensor(picked_s, dtype=torch.float32, device=device),
            torch.tensor(picked, dtype=torch.long, device=device))
