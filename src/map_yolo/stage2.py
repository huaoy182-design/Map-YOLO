"""第二阶段图像处理和单方法工作进程。检测入口只接收图像和检测参数。"""

import argparse
import json
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sahi.predict import POSTPROCESS_NAME_TO_CLASS
from sahi.prediction import ObjectPrediction
from sahi.slicing import get_slice_bboxes

from .background import estimate_background
from .config import ROOT
from .crop import crop_image, map_regions, restore_predictions, sum_area, union_area
from .detectors import build_detector
from .experiment import read_bgr
from .region_select import select_regions
from .residual import compute_residual, threshold_residual
from .visualization import detection_image, overlay_boxes, residual_heatmap, save_png


MODES = ("full", "sahi", "residual")


def analysis_image(image, long_side):
    """保持宽高比，短边按最接近的整数取整。小图保持原尺寸。"""
    h, w = image.shape[:2]
    scale = min(1, long_side / max(h, w))
    if scale == 1:
        return image
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def build_merger(slicing):
    """与 SAHI 使用同一种原图框合并方法、指标和阈值。"""
    return POSTPROCESS_NAME_TO_CLASS[slicing["postprocess_type"]](
        match_threshold=slicing["postprocess_match_threshold"],
        match_metric=slicing["postprocess_match_metric"],
        class_agnostic=slicing["postprocess_class_agnostic"],
    )


def residual_detect(image, predict, merge, cfg):
    """先做普通 YOLO，再只在图像本身产生的候选窗口中二次检测。"""
    base = predict(image)
    small = analysis_image(image, cfg["analysis_long_side"])
    bg = estimate_background(small, **cfg["background"])
    residual = compute_residual(small, bg, **cfg["residual"])
    mask = threshold_residual(residual, **cfg["threshold"])
    regions = select_regions(mask, **cfg["region_select"])
    boxes = map_regions(regions, small.shape, image.shape, **cfg["crop"])
    extra = []
    for box in boxes:
        extra.extend(restore_predictions(predict(crop_image(image, box)), box))
    if extra:
        # 同图检测与裁剪检测都会产生原图坐标，统一交给 SAHI 的框合并器。
        objects = [ObjectPrediction(bbox=d["xyxy"], category_id=d["class_id"], score=d["confidence"])
                   for d in base + extra]
        merged = [{"xyxy": obj.bbox.to_xyxy(), "class_id": obj.category.id, "confidence": obj.score.value}
                  for obj in merge(objects)]
    else:
        merged = base
    return merged, boxes, (bg, residual, mask), len(regions)


def execute(image, mode, predict, merger, cfg):
    """返回预测、候选裁剪和中间图。三种方法读取同一张原图。"""
    if mode == "residual":
        return residual_detect(image, predict, merger, cfg)
    return predict(image), [], None, 0


def stats_for_image(mode, image, boxes, count, base):
    """复算 SAHI 网格用于审计。面积在计时之外统计。"""
    h, w = image.shape[:2]
    if mode == "sahi":
        keys = ("slice_height", "slice_width", "overlap_height_ratio", "overlap_width_ratio")
        boxes = get_slice_bboxes(h, w, **{k: base["slicing"][k] for k in keys})
    return dict(width=w, height=h, candidate_count=count if mode == "residual" else None,
                crop_count=len(boxes), crop_area_ratio=union_area(boxes) / (h * w),
                crop_sum_ratio=sum_area(boxes) / (h * w), crop_boxes=boxes)


def save_artifacts(path, source, image, mode, detections, boxes, planes):
    """记录第一轮的可视化。原图保留原文件字节，裁剪使用高清原图像素。"""
    path.mkdir(parents=True, exist_ok=True)
    save_png(path / f"{mode}.png", detection_image(image, detections))
    if mode == "residual":
        shutil.copyfile(source, path / f"original{source.suffix.lower()}")
        bg, residual, mask = planes
        save_png(path / "background.png", bg)
        save_png(path / "residual_heatmap.png", residual_heatmap(residual))
        save_png(path / "anomaly_mask.png", mask)
        save_png(path / "candidates.png", overlay_boxes(image, boxes))
        folder = path / "crops"
        folder.mkdir()
        for index, box in enumerate(boxes):
            save_png(folder / f"{index:03d}.png", crop_image(image, box))


@torch.inference_mode()
def run_method(cfg, base, mode, out):
    """方法单独启动，先做正式计时，再作一次低阈值 AP 预测。"""
    seed = base["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    gpu = torch.device(base["device"]) if base["device"].startswith("cuda") else None
    merger = build_merger(base["slicing"])
    batches = []

    def detector(conf):
        return build_detector("sahi" if mode == "sahi" else "full", ROOT / base["weights"],
                              base["device"], base["imgsz"], conf, base["slicing"],
                              options=base["prediction"], record_batch=batches.append)

    predict = detector(base["conf"])
    with (out / f"{mode}.jsonl").open("x", encoding="utf-8") as stream:
        for index, name in enumerate(base["images"]):
            source = ROOT / name
            for _ in range(base["warmup"]):
                batches.clear()
                execute(read_bgr(source), mode, predict, merger, cfg)
            for repeat in range(base["repeats"]):
                batches.clear()
                if gpu is not None:
                    torch.cuda.synchronize(gpu)
                    torch.cuda.reset_peak_memory_stats(gpu)
                start = time.perf_counter_ns()
                image = read_bgr(source)
                detections, boxes, planes, count = execute(image, mode, predict, merger, cfg)
                if gpu is not None:
                    torch.cuda.synchronize(gpu)
                elapsed = (time.perf_counter_ns() - start) / 1e6
                allocated = torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu is not None else None
                reserved = torch.cuda.max_memory_reserved(gpu) / 2**20 if gpu is not None else None
                if {b.device for b in batches} != {base["device"]}:
                    raise RuntimeError("框架实际推理设备与配置不一致")
                stats = stats_for_image(mode, image, boxes, count, base)
                model_inputs = sum(b.inputs for b in batches)
                extra_full = mode == "sahi" and stats["crop_count"] > 1 and base["slicing"]["perform_standard_pred"]
                expected = stats["crop_count"] + int(mode != "sahi" or extra_full)
                if model_inputs != expected:
                    raise RuntimeError(f"实际模型输入 {model_inputs}，预期 {expected}")
                row = dict(image_index=index, image=name, repeat=repeat + 1, e2e_ms=elapsed,
                           inference_ms=sum(b.inference_ms for b in batches), model_inputs=model_inputs,
                           allocated_mib=allocated, reserved_mib=reserved, detections=detections, **stats)
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if repeat == 0:
                    save_artifacts(out / "images" / f"{index:03d}", source, image, mode, detections, boxes, planes)
    del predict
    if cfg["ap_conf"] is not None:
        # 对全部图像做同一个分数较低的额外运行。这里仍然没有读取标注。
        predict = detector(cfg["ap_conf"])
        with (out / f"{mode}.ap.jsonl").open("x", encoding="utf-8") as stream:
            for index, name in enumerate(base["images"]):
                batches.clear()
                detections, _, _, _ = execute(read_bgr(ROOT / name), mode, predict, merger, cfg)
                stream.write(json.dumps(dict(image_index=index, image=name, detections=detections),
                                        ensure_ascii=False, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=MODES)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    read = lambda name: json.loads((args.out / name).read_text(encoding="utf-8"))
    run_method(read("detector_config.json"), read("baseline.json"), args.mode, args.out)
