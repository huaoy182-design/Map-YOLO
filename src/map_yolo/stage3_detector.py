"""共享模型推理、无标注窗口生成和双分支坐标回映。"""

import math
import time

from ultralytics import YOLO

from .crop import crop_image, restore_predictions
from .detectors import _record_batch
from .dual_branch import fuse_preserving, prioritize
from .multiscale_residual import make_response
from .ranked_regions import propose_regions
from .visdrone import CLASS_NAMES, effective_scales


def clean_boxes(results):
    """丢弃网络后处理后宽高不是正数的框，保留原始分数与类别。"""
    data = results.boxes.cpu()
    return [dict(xyxy=coords, class_id=int(category), confidence=score)
            for coords, category, score in zip(data.xyxy.tolist(), data.cls.tolist(), data.conf.tolist())
            if coords[0] < coords[2] and coords[1] < coords[3]]


class Predictor:
    """同一模型对象用于全图初检和窗口复检，避免重复载入。"""

    def __init__(self, path, device, size, conf, iou, limit):
        self.model = YOLO(str(path), task="detect")
        if tuple(self.model.names.values()) != CLASS_NAMES:
            raise ValueError("模型的类别顺序与 VisDrone 数据不同")
        self.batches = []
        self.model.add_callback("on_predict_batch_end", self._record)
        self.options = dict(device=device, imgsz=size, conf=conf, iou=iou,
                            max_det=limit, verbose=False, agnostic_nms=False)

    def _record(self, predictor):
        _record_batch(predictor, record=self.batches.append)

    def predict(self, images):
        """使用与单图相同的 Ultralytics 接口。批内窗口尽可能同尺寸。"""
        if not images:
            return []
        results = self.model.predict(source=images, **self.options)
        if len(results) != len(images):
            raise RuntimeError("YOLO 输入数与返回结果数不同")
        return [clean_boxes(result) for result in results]

    def stats(self):
        devices = {b.device for b in self.batches}
        if devices != {self.options["device"]}:
            raise RuntimeError(f"YOLO 记录设备与配置不同：{devices}")
        return sum(b.inference_ms for b in self.batches), sum(b.inputs for b in self.batches)


def propose_image(image, profile):
    """候选只依赖像素和实验配置。"""
    response, mask, timing = make_response(image, profile["response"])
    start = time.perf_counter_ns()
    candidates = propose_regions(mask, response, image.shape, profile["regions"])
    timing["select_ms"] = (time.perf_counter_ns() - start) / 1e6
    return candidates, timing


def choose_dual(candidates, baseline, cfg, budget):
    return prioritize(candidates, baseline, tiny_px=cfg["tiny_px"], reliable_conf=cfg["reliable_conf"],
                      coverage=cfg["reliable_coverage"], budget=budget)


def predict_windows(image, windows, detector, batch_size):
    """对原图窗口按批推理，再逐窗口还原坐标。"""
    for start in range(0, len(windows), batch_size):
        group = windows[start:start + batch_size]
        results = detector.predict([crop_image(image, box) for box in group])
        yield from (restore_predictions(predictions, box) for predictions, box in zip(results, group))


def tiny_predictions(predictions, shape, imgsz, threshold):
    """只保留预测框在全图输入下确属极小的补检，使用图像尺寸与模型预测。"""
    h, w = shape[:2]
    sx, sy = effective_scales(w, h, imgsz)
    return [d for d in predictions if
            math.sqrt((d["xyxy"][2] - d["xyxy"][0]) * (d["xyxy"][3] - d["xyxy"][1]) * sx * sy) < threshold]


def detect_dual(image, detector, cfg, profile):
    """全图初检、候选排序、批量复检与保持原结果的融合。"""
    baseline, = detector.predict([image])
    candidates, timing = propose_image(image, profile)
    start = time.perf_counter_ns()
    chosen = choose_dual(candidates, baseline, cfg, cfg["budget"])
    timing["select_ms"] += (time.perf_counter_ns() - start) / 1e6
    boxes = [r["box"] for r in chosen]
    extra = [d for rows in predict_windows(image, boxes, detector, cfg["batch_size"]) for d in rows]
    start = time.perf_counter_ns()
    if threshold := cfg.get("max_recovered_effective_px"):
        extra = tiny_predictions(extra, image.shape, cfg["imgsz"], threshold)
    predictions = fuse_preserving(baseline, extra, iou_threshold=cfg["fuse_iou"], max_det=cfg["max_det"])
    timing["fusion_ms"] = (time.perf_counter_ns() - start) / 1e6
    if predictions[:len(baseline)] != baseline:
        raise RuntimeError("分支 A 的输出被改动")
    return predictions, baseline, chosen, len(candidates), timing
