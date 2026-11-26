"""两条基线的适配器。外部均传入 OpenCV 解码的 BGR 图像，得到原图坐标。"""

from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ultralytics import YOLO


class InferenceBatch(NamedTuple):
    """一次 YOLO 批次处理的输入数、推理阶段总毫秒数、实际执行设备。"""

    inputs: int
    inference_ms: float
    device: str


def _record_batch(predictor, *, record: Callable[[InferenceBatch], None]) -> None:
    """框架已为每个输入分摊批次耗时，相加还原总耗时，即使图上没有检测框。"""
    results = predictor.results
    record(InferenceBatch(len(results), sum(result.speed["inference"] for result in results),
                          str(predictor.device)))


def _predict_full(bgr: np.ndarray, *, model: YOLO, device: str, imgsz: int, conf: float, options: dict) -> list[dict]:
    """把整张图交给 YOLO，通过公开的 Results 接口读取结果。"""
    result = model.predict(source=bgr, device=device, imgsz=imgsz, conf=conf, verbose=False, **options)[0]
    # 一次性把框复制到 CPU，避免为每个坐标单独发起 GPU 传输。
    boxes = result.boxes.cpu()
    return [
        {"xyxy": coords, "class_id": int(class_id), "confidence": score}
        for coords, class_id, score in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())
    ]


def _predict_sahi(bgr: np.ndarray, *, model, slicing: dict) -> list[dict]:
    """由 SAHI 完成裁剪、逐片推理、坐标平移和跨片合并。"""
    # OpenCV 数组按蓝绿红排列，SAHI 接收红绿蓝数组。
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    predictions = get_sliced_prediction(
        image=rgb,
        detection_model=model,
        verbose=0,
        # 固定配置指定的合并方法，便于在低置信度阈值下做消融实验。
        force_postprocess_type=True,
        **slicing,
    )
    return [
        {
            "xyxy": [float(value) for value in obj.bbox.to_xyxy()],
            "class_id": int(obj.category.id),
            "confidence": float(obj.score.value),
        }
        for obj in predictions.object_prediction_list
    ]


def build_detector(
    mode: str,
    weights: str | Path,
    device: str,
    imgsz: int,
    conf: float,
    slicing: dict | None = None,
    *,
    options: dict | None = None,
    record_batch: Callable[[InferenceBatch], None] | None = None,
) -> Callable[[np.ndarray], list[dict]]:
    """载入一次模型，返回可以反复调用的单图检测函数。

    imgsz 是网络输入的目标边长。切片宽高描述原图中的像素范围。
    每个结果的 xyxy 依次是左、上、右、下的原图像素坐标。
    """
    options = dict(options or {})
    if mode == "full":
        model = YOLO(str(weights), task="detect")
        predict = partial(_predict_full, model=model, device=device, imgsz=imgsz, conf=conf, options=options)
    elif mode == "sahi":
        wrapper = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=str(weights),
            device=device,
            image_size=imgsz,
            confidence_threshold=conf,
        )
        # SAHI 自己传入 conf、device、imgsz，其余参数从底层 YOLO 的预测配置读取。
        model = wrapper.model
        model.overrides.update(options)
        predict = partial(_predict_sahi, model=wrapper, slicing=dict(slicing or {}))
    else:
        raise ValueError(f"未知检测模式 {mode!r}，可选值为 full 或 sahi")
    if record_batch is not None:
        # SAHI 会调用这里的同一个 YOLO 对象。用公开回调采集框架已有计时。
        model.add_callback("on_predict_batch_end", partial(_record_batch, record=record_batch))
    return predict
