"""运行离线真值中心裁剪诊断。输入和输出仅供对照实验使用。"""

import argparse
import json
import random
from collections import defaultdict
from datetime import datetime
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from run_experiment import ROOT, save_json, sha256
from map_yolo.crop import crop_image
from map_yolo.detectors import build_detector
from map_yolo.environment import collect_environment
from map_yolo.experiment import read_bgr
from map_yolo.oracle import box_iou, centered_crop, read_target_sample, record_crop
from map_yolo.visdrone import CLASS_NAMES
from map_yolo.visdrone_metrics import _ignore_integral


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_config(path):
    cfg = read_json(path)
    expected = {"scale_run", "annotations", "weights", "output", "seed", "targets_per_bin", "bin_edges",
                "crop_sides", "imgsz", "device", "operating_conf", "ap_conf", "iou", "match_iou",
                "max_det", "warmup", "tiny_threshold"}
    if not isinstance(cfg, dict) or set(cfg) != expected:
        raise ValueError("Oracle 配置字段须与 configs/stage3_oracle.json 一致")
    numbers = (("seed", 0), ("targets_per_bin", 1), ("max_det", 1), ("warmup", 0))
    if any(type(cfg[key]) is not int or cfg[key] < low for key, low in numbers) or cfg["seed"] >= 2**32:
        raise ValueError("随机种子、每桶抽样数、最大框数或预热次数无效")
    if cfg["imgsz"] != 640 or cfg["device"] not in ("cpu", "cuda:0"):
        raise ValueError("Oracle 仅使用冻结的 640 输入和 cpu 或 cuda:0 设备")
    for key in ("bin_edges", "crop_sides"):
        values = cfg[key]
        if (not isinstance(values, list) or not values or any(type(x) is not int for x in values)
                or values != sorted(set(values))):
            raise ValueError(f"{key} 须为递增、不重复的整数列表")
    if cfg["bin_edges"][0] != 0 or cfg["crop_sides"][0] < 1:
        raise ValueError("分桶须从 0 开始，裁剪边长须为正整数")
    if not 0 <= cfg["ap_conf"] <= cfg["operating_conf"] <= 1 or not 0 < cfg["match_iou"] <= 1:
        raise ValueError("置信度或 IoU 匹配阈值无效")
    return cfg


def frozen_inputs(cfg):
    """确认全图结果、标注与模型相互对应，再生成本轮输入指纹。"""
    scale = ROOT / cfg["scale_run"]
    paths = dict(config=scale / "config.json", manifest=scale / "manifest.json",
                 scale_summary=scale / "scale_summary.json",
                 development_metrics=scale / "development-640-scale.json",
                 targets_csv=scale / "development-640-targets.csv",
                 work_predictions=scale / "development-640-work.jsonl",
                 ap_predictions=scale / "development-640-ap.jsonl",
                 annotations=ROOT / cfg["annotations"], weights=ROOT / cfg["weights"])
    hashes = {key: sha256(path) for key, path in paths.items()}
    source = read_json(paths["config"])
    approved = read_json(paths["manifest"])
    report = read_json(paths["development_metrics"])
    selection = read_json(paths["scale_summary"])["selected_threshold"]
    if (approved["status"] != "completed" or approved["weight_sha256"] != hashes["weights"]
            or report["annotations_sha256"] != hashes["annotations"]
            or report["split"] != "development" or report["imgsz"] != cfg["imgsz"]):
        raise ValueError("全图结果、标注或冻结权重不匹配")
    if selection is None or cfg["tiny_threshold"] != selection["threshold_px"]:
        raise ValueError("Oracle 极小阈值须采用独立参数集选出的值")
    for key in ("max_det", "iou", "match_iou", "operating_conf", "ap_conf"):
        if cfg[key] != source[key]:
            raise ValueError(f"Oracle 参数须与全图诊断一致：{key}")
    report_edges = [row["lower_px"] for row in report["metrics"]["bins"]]
    if cfg["bin_edges"] != report_edges:
        raise ValueError("Oracle 分桶须与全图尺度诊断一致")
    return paths, hashes


def attach_baseline_boxes(samples, paths):
    """用全图原始预测定位 CSV 记录的匹配框，便于绘制同一目标的配对案例。"""
    for point in ("work", "ap"):
        with paths[f"{point}_predictions"].open(encoding="utf-8") as stream:
            image_results = {row["image"]: row["detections"] for row in map(json.loads, stream)}
        for target in samples:
            baseline = target["baseline"]
            baseline[f"{point}_match"] = None
            if not baseline[f"{point}_matched"]:
                continue
            for box in image_results[Path(target["image"]).name]:
                official_class = box["class_id"] + 1
                iou = box_iou(box["xyxy"], target["gt_xyxy"])
                if (official_class == target["category_id"]
                        and abs(box["confidence"] - baseline[f"{point}_confidence"]) < 1e-8
                        and abs(iou - baseline[f"{point}_iou"]) < 1e-7):
                    baseline[f"{point}_match"] = {**box, "class_id": official_class, "iou": iou}
                    break
            if baseline[f"{point}_match"] is None:
                raise ValueError(f"全图 CSV 的匹配框无法对应原预测：{target['annotation_id']} ({point})")


@torch.inference_mode()
def run(cfg, labels, samples, output):
    """每张源图只解码一次，每个标注重复做五种边长的裁剪。"""
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if cfg["device"] == "cuda:0" and not torch.cuda.is_available():
        raise RuntimeError("当前环境未发现可用 CUDA 设备")

    batches = []
    detector = build_detector(
        "full", ROOT / cfg["weights"], cfg["device"], cfg["imgsz"], cfg["ap_conf"],
        options=dict(iou=cfg["iou"], max_det=cfg["max_det"], agnostic_nms=False),
        record_batch=batches.append,
    )
    names = detector.keywords["model"].names
    if tuple(names[i] for i in range(len(names))) != CLASS_NAMES:
        raise RuntimeError("Oracle 权重的类别顺序与 VisDrone 十类不一致")

    ignored = defaultdict(list)
    for row in labels["ignored_regions"]:
        ignored[row["image_id"]].append(row)
    image_root = Path(labels["image_root"])
    settings = {key: cfg[key] for key in ("imgsz", "operating_conf", "ap_conf", "match_iou")}
    with (output / "oracle_targets.jsonl").open("x", encoding="utf-8") as stream:
        for index, (image_id, targets) in enumerate(groupby(samples, key=lambda row: row["image_id"])):
            targets = list(targets)
            first = targets[0]
            frame = read_bgr(image_root / first["image"])
            width, height = first["width"], first["height"]
            if frame.shape[:2] != (height, width):
                raise ValueError(f"源图尺寸与标注不一致：{first['image']}")
            integral = _ignore_integral(ignored[image_id], width, height)
            if index == 0:
                warmup = centered_crop(first["gt_xyxy"], width, height, cfg["crop_sides"][0])
                pixels = crop_image(frame, warmup)
                for _ in range(cfg["warmup"]):
                    detector(pixels)
            for target in targets:
                crops = []
                for side in cfg["crop_sides"]:
                    crop = centered_crop(target["gt_xyxy"], width, height, side)
                    batches.clear()
                    predictions = detector(crop_image(frame, crop))
                    if len(batches) != 1 or batches[0].device != cfg["device"] or batches[0].inputs != 1:
                        raise RuntimeError("模型推理设备或批次数据与配置不符")
                    evidence = record_crop(target, crop, side, predictions, ignore_integral=integral, **settings)
                    evidence["inference_ms"] = batches[0].inference_ms
                    crops.append(evidence)
                stream.write(json.dumps(dict(target, crops=crops), allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            print(f"Oracle 已完成第 {index + 1} 张源图，共 {len(targets)} 个目标", flush=True)
    return len(samples) * len(cfg["crop_sides"])


def launch(config_path):
    cfg = read_config(config_path)
    paths, hashes = frozen_inputs(cfg)
    labels = read_json(paths["annotations"])
    selection = {key: cfg[key] for key in ("seed", "bin_edges", "targets_per_bin", "tiny_threshold")}
    samples, bins = read_target_sample(paths["targets_csv"], labels, **selection)
    attach_baseline_boxes(samples, paths)
    for entry in bins:
        if entry["shortfall"]:
            print(f"样本不足：[{entry['lower_px']}, {entry['upper_px']}) "
                  f"共有 {entry['available']} 个，已全取", flush=True)

    now = datetime.now().astimezone()
    output = ROOT / cfg["output"] / now.strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(f"Oracle 输出 {output}", flush=True)
    save_json(output / "config.json", cfg)
    save_json(output / "target_sample.json", dict(**selection, bins=bins, targets=samples))
    image_root = Path(labels["image_root"])
    source_code = [Path(__file__).resolve(), *(
        ROOT / "src/map_yolo" / f"{filename}.py"
        for filename in ("oracle", "crop", "visdrone", "visdrone_metrics", "detectors", "experiment")
    )]
    manifest = dict(
        status="running", started=now.isoformat(), images=len({row["image_id"] for row in samples}),
        target_count=len(samples), tiny_count=sum(row["tiny"] for row in samples), image_root=image_root.as_posix(),
        weight_sha256=hashes["weights"], py_inputs={key: path.as_posix() for key, path in paths.items()},
        sha256_inputs=hashes, sha256_config=sha256(output / "config.json"),
        sha256_target_sample=sha256(output / "target_sample.json"),
        sha256_source={path.relative_to(ROOT).as_posix(): sha256(path) for path in source_code},
        sha256_images={name: sha256(image_root / name) for name in sorted({row["image"] for row in samples})},
    )
    save_json(output / "manifest.json", manifest)
    try:
        save_json(output / "environment.json", collect_environment())
        crop_count = run(cfg, labels, samples, output)
        manifest.update(status="completed", crop_count=crop_count,
                        sha256_results=sha256(output / "oracle_targets.jsonl"))
    except BaseException as err:
        manifest.update(status="failed", error=str(err))
        raise
    finally:
        manifest["finished"] = datetime.now().astimezone().isoformat()
        save_json(output / "manifest.json", manifest)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage3_oracle.json")
    print(f"Oracle 完成 {launch(parser.parse_args().config)}")
