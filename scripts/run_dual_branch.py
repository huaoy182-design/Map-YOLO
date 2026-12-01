"""用独立参数集验证分支 A 保留、候选尺度排序和补检框回映。"""

import argparse
import json
import statistics
import time
from datetime import datetime
from pathlib import Path

import cv2
import torch

from predict_visdrone import image_paths
from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json, read_rows
from map_yolo.crop import union_area
from map_yolo.experiment import read_bgr
from map_yolo.scale_metrics import analyze_scales
from map_yolo.stage3_detector import Predictor, detect_dual
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


@torch.inference_mode()
def infer(images, cfg, profile, out):
    """两种置信度分别运行，操作点的逐阶段耗时可直接汇总。"""
    gpu = torch.device(cfg["device"]) if cfg["device"].startswith("cuda") else None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    for score, conf in (("work", cfg["operating_conf"]), ("ap", cfg["ap_conf"])):
        model = Predictor(ROOT / cfg["weights"], cfg["device"], cfg["imgsz"], conf, cfg["detector_iou"], cfg["max_det"])
        for _ in range(cfg["warmup"]):
            model.batches.clear()
            detect_dual(read_bgr(images[0]), model, cfg, profile)
        with (out / f"{score}.jsonl").open("x", encoding="utf-8") as stream:
            for image in images:
                model.batches.clear()
                if gpu is not None:
                    torch.cuda.synchronize(gpu)
                    torch.cuda.reset_peak_memory_stats(gpu)
                start = time.perf_counter_ns()
                pixels = read_bgr(image)
                restored, original, selected, count, times = detect_dual(pixels, model, cfg, profile)
                if gpu is not None:
                    torch.cuda.synchronize(gpu)
                e2e = (time.perf_counter_ns() - start) / 1e6
                inference, inputs = model.stats()
                if inputs != len(selected) + 1:
                    raise RuntimeError("初检和裁剪输入总数异常")
                allocated = torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu is not None else None
                reserved = torch.cuda.max_memory_reserved(gpu) / 2**20 if gpu is not None else None
                h, w = pixels.shape[:2]
                row = dict(image=image.name, width=w, height=h, e2e_ms=e2e, inference_ms=inference,
                           peak_allocated_mib=allocated, peak_reserved_mib=reserved, model_inputs=inputs,
                           candidate_count=count, selected=selected, baseline=original, predictions=restored,
                           union_ratio=union_area([p["box"] for p in selected])/(h*w), **times)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
        del model


def compare_targets(matched_a, matched_g, tiny):
    """使用同一标注编号统计找回与损失。"""
    by_id = {row["annotation_id"]: row for row in matched_g}
    subset = [row for row in matched_a if not tiny or row["equivalent_side_px"] < tiny]
    pairs = [(a["matched"], by_id[a["annotation_id"]]["matched"]) for a in subset]
    missed = sum(not a for a, _ in pairs)
    gain = sum(not a and g for a, g in pairs)
    return dict(gt=len(pairs), baseline=sum(a for a,_ in pairs), dual=sum(g for _,g in pairs),
                missed=missed, recovered=gain, lost=sum(a and not g for a,g in pairs),
                recovery=gain/missed if missed else None)


def evaluate(cfg, out, annotations):
    """检测完成后读取标注和原始预测。"""
    original = read_json(annotations)
    ids = {row["file_name"]: row["id"] for row in original["images"]}
    predictions = {}
    for score in ("work", "ap"):
        rows = read_rows(out / f"{score}.jsonl")
        for method in ("baseline", "predictions"):
            predictions[f"{score}-{method}"] = {ids[r["image"]]: r[method] for r in rows}
        if score == "work":
            operating = rows
    truth, clean, audit = prepare_visdrone_evaluation(original, predictions,
                                                       category_id_map={i: i+1 for i in range(10)})
    reports = {}
    targets = {}
    for method in ("baseline", "predictions"):
        reports[method], targets[method] = analyze_scales(
            truth, clean[f"work-{method}"], clean[f"ap-{method}"], imgsz=cfg["imgsz"],
            iou_threshold=cfg["match_iou"], max_detections=cfg["max_det"], bins=(0,2,4,8,16,32,64),
        )
    keys = ("e2e_ms", "inference_ms", "background_ms", "residual_ms", "threshold_ms", "select_ms",
            "fusion_ms", "union_ratio", "candidate_count", "model_inputs")
    summary = dict(audit=audit, metrics=reports, timing={k: statistics.mean(r[k] for r in operating) for k in keys},
                   preserve_all_base=all(r["predictions"][:len(r["baseline"])] == r["baseline"] for r in operating),
                   all=compare_targets(targets["baseline"], targets["predictions"], None),
                   tiny=compare_targets(targets["baseline"], targets["predictions"], cfg["tiny_px"]))
    save_json(out / "summary.json", summary)


def launch(config):
    cfg = read_json(config)
    source = ROOT / cfg["dataset"]
    images = image_paths(read_json(source), cfg["split"])
    profile = read_json(ROOT / cfg["profiles"])[cfg["residual_profile"]]
    out = ROOT / cfg["output"] / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    cv2.setNumThreads(cfg["opencv_threads"])
    save_json(out / "config.json", cfg)
    save_json(out / "candidate_profile.json", profile)
    print(out, flush=True)
    infer(images, cfg, profile, out)
    annotations = source.parent / f"{cfg['split']}.json"
    evaluate(cfg, out, annotations)
    save_json(out / "manifest.json", dict(status="completed", weight_sha256=sha256(ROOT/cfg["weights"]),
                                         annotations_sha256=sha256(annotations), count=len(images)))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage3_dual.json")
    print(f"双分支验证完成 {launch(parser.parse_args().config)}")
