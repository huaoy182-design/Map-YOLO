"""共享冻结权重生成图像预测。多预算质量测试复用窗口推理，真实测速用独立入口。"""

import argparse
import gzip
import json
import time
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

import cv2
import torch
from torchvision.ops import batched_nms

from predict_visdrone import image_paths
from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json
from map_yolo.benchmark_windows import windows_for
from map_yolo.crop import union_area
from map_yolo.dual_branch import fuse_preserving
from map_yolo.environment import collect_environment
from map_yolo.experiment import read_bgr
from map_yolo.stage2 import build_merger
from map_yolo.stage3_detector import Predictor, choose_dual, predict_windows, propose_image, tiny_predictions
from sahi.prediction import ObjectPrediction


TIMES = ("background_ms", "residual_ms", "threshold_ms", "resize_ms", "select_ms")


def benchmark_inputs(cfg):
    """仅加载候选配置、锁定权重和图像名单。这里不打开真实标注。"""
    resolved = dict(cfg, stage2=read_json(ROOT / cfg["stage2_config"]))
    resolved["native_merger"] = build_merger(read_json(ROOT / resolved["stage2"]["baseline_config"])["slicing"])
    cv2.setNumThreads(cfg["opencv_threads"])
    torch.set_num_threads(cfg["cpu_torch_threads"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    profile = read_json(ROOT / cfg["profiles"])[cfg["residual_profile"]]
    return read_json(ROOT / cfg["dataset"]), profile, resolved


def budgets_for(method, cfg):
    if method in ("A", "B"):
        return [0]
    if method == "EN":
        return [24]
    return cfg["budgets"]


def make_predictor(method, cfg, conf):
    size = cfg["high_imgsz"] if method == "B" else cfg["imgsz"]
    return Predictor(ROOT / cfg["weights"], cfg["device"], size, conf, cfg["detector_iou"], cfg["max_det"])


def select_windows(method, frame, base, profile, cfg, name, budget, cached=None):
    """F/G 共享响应，G 再根据尺度和全图覆盖重排。"""
    if method in ("F", "G"):
        candidates, times = cached if cached is not None else propose_image(frame, profile)
        times = dict(times, candidate_count=len(candidates))
        start = time.perf_counter_ns()
        chosen = choose_dual(candidates, base, cfg, budget) if method == "G" else candidates[:budget]
        times["select_ms"] += (time.perf_counter_ns()-start)/1e6
        return [tuple(r["box"]) for r in chosen], times
    if method in ("A", "B"):
        return [], dict.fromkeys((*TIMES, "candidate_count"), 0)
    windows, timing = windows_for(method, frame, base, profile, cfg, name)
    return windows[:budget], timing


def fuse(method, base, split_detections, shape, cfg):
    """固定窗对照共用同类 NMS。G 保留 A，EN 复用第二阶段融合规则。"""
    extra = [det for crop in split_detections for det in crop]
    if not extra:
        return base
    if method == "G":
        limited = tiny_predictions(extra, shape, cfg["imgsz"], cfg["max_recovered_effective_px"])
        return fuse_preserving(base, limited, iou_threshold=cfg["fuse_iou"], max_det=cfg["max_det"])
    combined = base + extra
    if method == "EN":
        objects = [ObjectPrediction(bbox=d["xyxy"], category_id=d["class_id"], score=d["confidence"])
                   for d in combined]
        merged = cfg["native_merger"](objects)
        return [dict(xyxy=r.bbox.to_xyxy(), class_id=r.category.id, confidence=r.score.value)
                for r in sorted(merged, key=lambda r: -r.score.value)[:cfg["max_det"]]]
    coordinates = torch.tensor([d["xyxy"] for d in combined], dtype=torch.float64)
    scores = torch.tensor([d["confidence"] for d in combined], dtype=torch.float64)
    classes = torch.tensor([d["class_id"] for d in combined])
    keep = batched_nms(coordinates, scores, classes, cfg["fuse_iou"])
    return [combined[i] for i in keep[:cfg["max_det"]].tolist()]


@torch.inference_mode()
def single_request(image_path, method, budget, model, runtime_cfg, profile):
    """一次请求单独计时。包括读取、CPU 候选、所有模型调用和融合。"""
    cfg = runtime_cfg
    model.batches.clear()
    gpu = torch.device(cfg["device"]) if cfg["device"].startswith("cuda") else None
    if gpu is not None:
        torch.cuda.synchronize(gpu)
        torch.cuda.reset_peak_memory_stats(gpu)
    start = time.perf_counter_ns()
    frame = read_bgr(image_path)
    base, = model.predict([frame])
    windows, times = select_windows(method, frame, base, profile, cfg, image_path.name, budget)
    crops = list(predict_windows(frame, windows, model, cfg["batch_size"]))
    fusion_start = time.perf_counter_ns()
    detections = fuse(method, base, crops, frame.shape, cfg)
    fusion = (time.perf_counter_ns() - fusion_start) / 1e6
    if gpu is not None:
        torch.cuda.synchronize(gpu)
    e2e = (time.perf_counter_ns() - start) / 1e6
    inference, inputs = model.stats()
    allocated = torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu is not None else None
    reserved = torch.cuda.max_memory_reserved(gpu) / 2**20 if gpu is not None else None
    h, w = frame.shape[:2]
    return dict(image=image_path.name, e2e_ms=e2e, inference_ms=inference, fusion_ms=fusion,
                peak_allocated_mib=allocated, peak_reserved_mib=reserved, model_inputs=inputs,
                crop_boxes=windows, union_ratio=union_area(windows)/(h*w), detections=detections, **times)


@torch.inference_mode()
def quality_split(images, split, cfg, profile, destination, selected):
    """质量流水线对同一窗口去重推理。预测按指定预算重新融合。"""
    destination.mkdir(exist_ok=True)
    methods = {method: [b for b in budgets_for(method, cfg) if (method,b) in selected]
               for method in cfg["methods"]}
    methods = {m: b for m,b in methods.items() if b}
    for phase, conf in (("work", cfg["operating_conf"]), ("ap", cfg["ap_conf"])):
        low = make_predictor("A", cfg, conf)
        high = make_predictor("B", cfg, conf) if "B" in methods else None
        with ExitStack() as stack:
            streams = {(m,b): stack.enter_context(gzip.open(destination/f"{m}-{b}-{phase}.jsonl.gz.partial",
                         "wt", encoding="utf-8", compresslevel=1))
                       for m, budgets in methods.items() for b in budgets}
            for index, image in enumerate(images):
                frame = read_bgr(image)
                low.batches.clear()
                low_result, = low.predict([frame])
                if high:
                    high.batches.clear()
                    high_result, = high.predict([frame])
                shared = propose_image(frame, profile) if methods.keys() & {"F", "G"} else None
                window_lists = {m: select_windows(m, frame, low_result, profile, cfg, image.name, max(bs), shared)
                                for m, bs in methods.items()}
                unique = list(dict.fromkeys(tuple(box) for m,(boxes,_) in window_lists.items()
                                            if m != "EN" for box in boxes))
                window_outputs = dict(zip(unique, predict_windows(frame, unique, low, cfg["batch_size"])))
                # 原始第二阶段窗口形状不一，以独立批次运行，避免矩形填充受其他组影响。
                native = window_lists.get("EN", ([], {}))[0]
                native_outputs = dict(zip(native, predict_windows(frame, native, low, cfg["batch_size"])))
                h, w = frame.shape[:2]
                for method, budgets in methods.items():
                    common, times = window_lists[method]
                    cache = native_outputs if method == "EN" else window_outputs
                    base = high_result if method == "B" else low_result
                    for budget in budgets:
                        windows = [tuple(b) for b in common[:budget]]
                        preds = fuse(method, base, (cache[box] for box in windows), frame.shape, cfg)
                        row = dict(image=image.name, width=w, height=h, crop_boxes=windows,
                                   model_inputs=1+len(windows), candidate_count=times["candidate_count"],
                                   detections=preds)
                        streams[method,budget].write(json.dumps(row, allow_nan=False, separators=(",",":")) + "\n")
                if index % 25 == 0:
                    print(f"{split} {phase} {index+1}/{len(images)}", flush=True)
        for method, budget in streams:
            output = destination/f"{method}-{budget}-{phase}.jsonl.gz"
            output.with_suffix(".gz.partial").replace(output)
        del low, high


def launch(cfg_path, existing, split, only):
    cfg = read_json(cfg_path) if existing is None else read_json(existing/"config.json")
    data, profile, resolved = benchmark_inputs(cfg)
    out = existing or (ROOT / cfg["output"] / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f"))
    if existing is None:
        out.mkdir(parents=True)
        save_json(out/"config.json",cfg)
        save_json(out/"environment.json",collect_environment())
        save_json(out/"candidate_profile.json",profile)
        save_json(out/"manifest.json",dict(weight_sha256=sha256(ROOT/cfg["weights"]),
                  data_sha256=sha256(ROOT/cfg["dataset"]),
                  config_sha256=sha256(out/"config.json")))
    print(f"质量输出 {out}", flush=True)
    available = {(m,b) for m in cfg["methods"] for b in budgets_for(m,cfg)}
    selected = set(only) if only else available
    if not selected <= available:
        raise ValueError(f"未知方法预算组合：{selected - available}")
    quality_split(image_paths(data, split), split, resolved, profile, out/split, selected)
    print(f"质量预测完成 {out}", flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT/"configs/stage3_benchmark.json")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--split", choices=("parameters","official_val"), required=True)
    parser.add_argument("--only", nargs="+", help="可选的方法-预算，例如 A-0 G-8")
    args = parser.parse_args()
    pairs = [(entry.rsplit("-",1)[0], int(entry.rsplit("-",1)[1])) for entry in args.only or []]
    launch(args.config, args.run, args.split, pairs)
