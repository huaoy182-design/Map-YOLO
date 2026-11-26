"""单种基线的工作进程。按图预热，逐次计时，保留每次预测。"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from sahi.slicing import get_slice_bboxes

from .config import ROOT, load_config
from .detectors import build_detector


def read_bgr(path: Path) -> np.ndarray:
    """fromfile 支持 Windows 中文路径，imdecode 返回三通道 BGR 像素。"""
    data = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if frame is None:
        raise ValueError(f"图像解码失败：{path}")
    return frame


def draw_result(frame, predictions, path):
    """在独立像素副本上绘制类别编号、置信度及原图坐标框。"""
    canvas = frame.copy()
    for obj in predictions:
        x1, y1, x2, y2 = (round(v) for v in obj["xyxy"])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 220, 70), 2)
        label = f'#{obj["class_id"]} {obj["confidence"]:.2f}'
        cv2.putText(canvas, label, (max(x1, 0), max(y1 - 3, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (30, 120, 30), 1, cv2.LINE_AA)
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError(f"无法编码结果图：{path}")
    encoded.tofile(path)


def measure(path, predict, gpu, batches):
    """计时始于本地文件读取，止于 CPU 预测列表就绪且 GPU 已同步。"""
    batches.clear()
    if gpu is not None:
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)
    start = time.perf_counter_ns()
    frame = read_bgr(path)
    predictions = predict(frame)
    if gpu is not None:
        torch.cuda.synchronize(gpu)
    elapsed_ms = (time.perf_counter_ns() - start) / 1_000_000
    # 峰值包含驻留权重；allocated 是活跃张量，reserved 含缓存分配器保留空间。
    allocated = torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu is not None else None
    reserved = torch.cuda.max_memory_reserved(gpu) / 2**20 if gpu is not None else None
    devices = {batch.device for batch in batches}
    device = str(gpu) if gpu is not None else "cpu"
    if devices != {device}:
        raise RuntimeError(f"YOLO 推理设备或计时记录异常：预期 {device}，实测 {sorted(devices)}")
    record = dict(width=frame.shape[1], height=frame.shape[0], device=device, e2e_ms=elapsed_ms,
                  inference_ms=sum(batch.inference_ms for batch in batches),
                  model_inputs=sum(batch.inputs for batch in batches), model_batches=len(batches),
                  peak_allocated_mib=allocated, peak_reserved_mib=reserved,
                  detections=predictions)
    return frame, record


def summarize(records):
    """一张图、一种方法的实测分布。空检测也计入耗时。"""
    times = [r["e2e_ms"] for r in records]
    return dict(repeats=len(records), median_ms=statistics.median(times),
                mean_ms=statistics.mean(times), min_ms=min(times), max_ms=max(times),
                mean_inference_ms=statistics.mean(r["inference_ms"] for r in records),
                max_peak_allocated_mib=max((r["peak_allocated_mib"] for r in records
                                           if r["peak_allocated_mib"] is not None), default=None),
                max_peak_reserved_mib=max((r["peak_reserved_mib"] for r in records
                                          if r["peak_reserved_mib"] is not None), default=None),
                detection_counts=[len(r["detections"]) for r in records])


@torch.inference_mode()
def run_mode(cfg, mode, target):
    """一个进程只加载一种检测器，使两种方法各自拥有独立的 CUDA 缓存。"""
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    gpu = torch.device(cfg["device"]) if cfg["device"].startswith("cuda") else None
    if gpu is not None and not torch.cuda.is_available():
        raise RuntimeError("配置要求 CUDA，但当前 PyTorch 无法使用显卡，请运行环境检查")
    batches = []
    predict = build_detector(mode=mode, weights=ROOT / cfg["weights"], device=cfg["device"],
                             imgsz=cfg["imgsz"], conf=cfg["conf"], slicing=cfg["slicing"],
                             options=cfg["prediction"], record_batch=batches.append)
    target.mkdir()
    summaries = []
    with (target / "predictions.jsonl").open("x", encoding="utf-8") as stream:
        for index, name in enumerate(cfg["images"]):
            path = ROOT / name
            for _ in range(cfg["warmup"]):
                predict(read_bgr(path))
            records = []
            for repeat in range(1, cfg["repeats"] + 1):
                frame, record = measure(path, predict, gpu, batches)
                # 用实际送入 YOLO 的输入数校验 SAHI 网格，网格复算放在计时区间外。
                slices = 0
                if mode == "sahi":
                    grid = {k: cfg["slicing"][k] for k in ("slice_height", "slice_width",
                                                           "overlap_height_ratio", "overlap_width_ratio")}
                    slices = len(get_slice_bboxes(frame.shape[0], frame.shape[1], **grid))
                standard = int(mode == "full" or (slices > 1 and cfg["slicing"]["perform_standard_pred"]))
                if record["model_inputs"] != slices + standard:
                    raise RuntimeError(f"YOLO 输入数异常：预期 {slices + standard}，实测 {record['model_inputs']}")
                record.update(image=name, image_index=index, mode=mode, repeat=repeat,
                              slice_count=slices, standard_passes=standard)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                records.append(record)
                if repeat == 1:
                    draw_result(frame, record["detections"], target / f"{index:03d}.png")
            summary = dict(image=name, mode=mode, slice_count=slices, standard_passes=standard,
                           **summarize(records))
            summaries.append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)
    (target / "summary.json").write_text(json.dumps(summaries, indent=2, ensure_ascii=False),
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("mode", choices=["full", "sahi"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run_mode(load_config(args.config), args.mode, args.output)
