"""在开发和参数集逐项比较候选覆盖，真值只在候选落盘后读取。"""

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json, read_rows
from predict_visdrone import image_paths
from map_yolo.crop import union_area
from map_yolo.experiment import read_bgr
from map_yolo.multiscale_residual import make_response
from map_yolo.ranked_regions import propose_regions
from map_yolo.visdrone import effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


def profiles(cfg):
    """每个配置继承指定对照，并只改变表中显式声明的一项。"""
    resolved = {}
    for entry in cfg["profiles"]:
        name = entry["name"]
        parent = entry.get("parent", "reference")
        reference = dict(response=cfg["response"], regions=cfg["regions"])
        previous = resolved[parent] if name != "reference" else reference
        change = {(section, key) for section in ("response", "regions") for key in entry.get(section, {})}
        if name in resolved or len(change) != int(name != "reference"):
            raise ValueError(f"消融实验必须有唯一名称且每组只改变一个参数：{name}")
        resolved[name] = dict(response={**previous["response"], **entry.get("response", {})},
                              regions={**previous["regions"], **entry.get("regions", {})},
                              parent=parent if name != "reference" else None)
    return resolved


def collect(images, cfg, out):
    """运行单个因素配置。预测阶段的参数中只有图像与算法参数。"""
    with out.open("x", encoding="utf-8") as stream:
        for image in images:
            frame = read_bgr(image)
            start = time.perf_counter_ns()
            response, mask, times = make_response(frame, cfg["response"])
            select = time.perf_counter_ns()
            regions = propose_regions(mask, response, frame.shape, cfg["regions"])
            stop = time.perf_counter_ns()
            row = dict(image=image.name, width=frame.shape[1], height=frame.shape[0],
                       windows=regions, candidate_ms=(stop-start)/1e6,
                       select_ms=(stop-select)/1e6, **times)
            stream.write(json.dumps(row, allow_nan=False) + "\n")


def coverage_fractions(gt, crops):
    """每个 GT 对每个窗口计算交集占 GT 面积，不叠加碎片。"""
    if len(crops) == 0:
        return np.zeros((len(gt), 0))
    gt = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    crops = np.asarray(crops, dtype=np.float64).reshape(-1, 4)
    left = np.maximum(gt[:, None, :2], crops[None, :, :2])
    right = np.minimum(gt[:, None, 2:], crops[None, :, 2:])
    overlap = np.maximum(right - left, 0).prod(2)
    areas = (gt[:, 2:] - gt[:, :2]).prod(1)
    return overlap / areas[:, None]


def score(rows, labels, cfg):
    """所有标签只进入此离线阶段，先应用 VisDrone 官方忽略区规则。"""
    images = {im["file_name"]: im for im in labels["images"]}
    groups = defaultdict(list)
    for ann in labels["annotations"]:
        if not ann["iscrowd"]:
            x, y, w, h = ann["bbox"]
            groups[ann["image_id"]].append([x, y, x+w, y+h])
    results = {k: dict(all=0, tiny=0, total=0, tiny_total=0, ratio=[], counts=[]) for k in cfg["budgets"]}
    for row in rows:
        image = images[row["image"]]
        w, h = row["width"], row["height"]
        sx, sy = effective_scales(w, h, 640)
        targets = np.asarray(groups[image["id"]]).reshape(-1, 4)
        is_tiny = np.sqrt((targets[:, 2:] - targets[:, :2]).prod(axis=1) * sx * sy) < cfg["tiny_px"]
        boxes = [tuple(d["box"]) for d in row["windows"]]
        inside = coverage_fractions(targets, boxes)
        for budget, record in results.items():
            covers = (inside[:, :budget] >= cfg["coverage"]).any(axis=1)
            record["all"] += int(covers.sum())
            record["tiny"] += int(covers[is_tiny].sum())
            record["total"] += len(targets)
            record["tiny_total"] += int(is_tiny.sum())
            record["ratio"].append(union_area(boxes[:budget]) / (w*h))
            record["counts"].append(len(boxes[:budget]))
    return [dict(budget=budget, covered=r["all"], gt_count=r["total"],
                 candidate_recall=r["all"]/r["total"] if r["total"] else None,
                 tiny_covered=r["tiny"], tiny_count=r["tiny_total"],
                 tiny_recall=r["tiny"]/r["tiny_total"] if r["tiny_total"] else None,
                 mean_crop_ratio=statistics.mean(r["ratio"]), mean_windows=statistics.mean(r["counts"]))
            for budget,r in results.items()]


def launch(path):
    cfg = read_json(path)
    data = ROOT / cfg["dataset"]
    dataset = read_json(data)
    variants = profiles(cfg)
    cv2.setNumThreads(cfg["opencv_threads"])
    out = ROOT / cfg["output"] / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    save_json(out / "config.json", cfg)
    save_json(out / "profiles.json", variants)
    print(out, flush=True)
    for name, variant in variants.items():
        for subset in cfg["splits"]:
            collect(image_paths(dataset, subset), variant, out / f"{name}-{subset}.jsonl")
        print(f"完成图像选区 {name}", flush=True)
    # 候选全部落盘后才打开标签。
    result = []
    labels = {s: prepare_visdrone_evaluation(read_json(data.parent / f"{s}.json"), {})[0] for s in cfg["splits"]}
    for name, variant in variants.items():
        for subset in cfg["splits"]:
            rows = read_rows(out / f"{name}-{subset}.jsonl")
            times = {k: statistics.median(r[k] for r in rows) for k in
                     ("candidate_ms", "resize_ms", "background_ms", "residual_ms", "threshold_ms", "select_ms")}
            result.extend(dict(profile=name, parent=variant["parent"], split=subset, **times, **metrics)
                          for metrics in score(rows, labels[subset], cfg))
    save_json(out / "summary.json", result)
    with (out / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    save_json(out / "manifest.json", dict(status="completed", config_sha256=sha256(path),
              dataset_sha256=sha256(data), label_sha256={s: sha256(data.parent / f"{s}.json") for s in cfg["splits"]},
              code_sha256={source: sha256(ROOT/source) for source in (
                  "scripts/run_residual_ablation.py", "src/map_yolo/multiscale_residual.py", "src/map_yolo/ranked_regions.py")}))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage3_ablation.json")
    print(f"候选消融完成 {launch(parser.parse_args().config)}")
