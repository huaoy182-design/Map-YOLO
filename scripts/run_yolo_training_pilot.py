"""训练与评价 Mosaic 末期退出的配对实验。默认只检查输入和 CUDA。"""

import argparse
import math
import time
from pathlib import Path

import torch
import ultralytics

from eval_scale_specialization import CONF_GRID
from run_multires_detection import evaluate
from stage4_common import ROOT, load_preds, load_split, predict_split, read_json, save_json, save_preds, sha256

from map_yolo.recall_metrics import false_positives, match_split, recall_at
from map_yolo.stage1 import Stage1Detector
from map_yolo.stage1_train import RecallConfig, RecallTrainer


def validate(config):
    """核对既有样本清单、标签内容和调参数据边界。"""
    weights = ROOT / config["initial_weights"]
    dataset = ROOT / config["dataset"]
    manifest = dataset.parent / "manifest.json"
    output = ROOT / config["output"]
    rows = read_json(manifest)
    splits = {split: load_split(split) for split in ("parameters", "development")}
    held_out = {Path(image["file_name"]).stem for split in splits.values() for image in split["images"]}
    counts = {"train": config["train_images"], "val": config["monitor_images"]}
    for split, count in counts.items():
        current = {path.name for path in (dataset.parent / "images" / split).iterdir()
                   if path.suffix.lower() in {".jpg", ".png"}}
        listed = {row["file"] for row in rows[split]}
        if len(rows[split]) != count or current != listed or {Path(name).stem for name in current} & held_out:
            raise ValueError(f"样本清单异常或与调参集重叠：{split}")
        for row in rows[split]:
            label = dataset.parent / "labels" / split / Path(row["file"]).with_suffix(".txt")
            if sha256(label) != row["label_sha256"]:
                raise ValueError(f"标签与原始实验清单不一致：{label}")
    if not torch.cuda.is_available():
        raise RuntimeError("当前训练环境未检测到 CUDA")
    metadata = dict(init_sha256=sha256(weights), dataset_sha256=sha256(dataset),
                    manifest_sha256=sha256(manifest), torch=torch.__version__, cuda=torch.version.cuda,
                    ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0), counts=counts,
                    nominal_batches_per_arm=math.ceil(counts["train"] / config["train"]["batch"])
                    * config["train"]["epochs"],
                    evaluation_images={key: len(value["images"]) for key, value in splits.items()})
    return weights, dataset, output, splits, metadata


def train_arm(name, close_mosaic, config, weights, dataset, output, metadata):
    """两个实验臂使用相同配置，只有 close_mosaic 不同。"""
    folder = output / "training" / name
    record = folder / "training.json"
    checkpoint = folder / "weights/last.pt"
    settings = {**config["train"], "close_mosaic": close_mosaic, "max_det": config["max_det"]}
    if record.is_file():
        saved = read_json(record)
        if (saved["settings"] != settings or saved["inputs"] != metadata
                or saved["checkpoint_sha256"] != sha256(checkpoint)):
            raise ValueError(f"已有结果与当前配置不一致：{folder}")
        return checkpoint
    if folder.exists():
        raise RuntimeError(f"实验臂存在未完成日志，请保留旧日志并选择新输出目录：{folder}")
    print(f"PILOT_TRAIN_START {name}", flush=True)
    RecallTrainer.recall_cfg = RecallConfig(use_ignore_regions=True)
    RecallTrainer.model_builder = None
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trainer = RecallTrainer(overrides=dict(settings, model=str(weights), data=str(dataset),
                                           project=str(folder.parent), name=name, exist_ok=False))
    trainer.train()
    torch.cuda.synchronize()
    save_json(record, dict(settings=settings, inputs=metadata, checkpoint_sha256=sha256(checkpoint),
                           wall_seconds=time.perf_counter() - started,
                           peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20))
    print(f"PILOT_TRAIN_DONE {name}", flush=True)
    return checkpoint


def operating_curve(gt, predictions, config):
    size = config["reference_size"]
    objects, images = match_split(gt, predictions, ref_size=size, input_size=config["train"]["imgsz"])
    return [dict(confidence=conf, fp_per_image=false_positives(images, conf, "cls")["fp_per_image"],
                 regular_recall=recall_at(objects, conf, lo=config["regular_min_px"], mode="cls")["recall"],
                 tiny_recall=recall_at(objects, conf, hi=config["tiny_max_px"], mode="cls")["recall"])
            for conf in CONF_GRID]


def evaluate_arm(name, checkpoint, config, output, splits):
    """只在参数集选工作点，直接应用于开发集；两组都保留 AP 的低阈值原始预测。"""
    detector = Stage1Detector(checkpoint, config["train"]["imgsz"])
    summary = {}
    frozen_threshold = None
    for split, gt in splits.items():
        folder = output / "evaluation" / name / split
        raw = folder / "predictions.pkl.gz"
        if raw.is_file():
            predictions = load_preds(raw)
        else:
            predictions = predict_split(detector, gt, conf=config["ap_score_floor"], max_det=config["max_det"])
            save_preds(raw, predictions)
        curve = operating_curve(gt, predictions, config)
        if split == "parameters":
            feasible = [row for row in curve if row["fp_per_image"] <= config["fp_per_image_budget"]]
            if not feasible:
                raise ValueError("统一阈值网格中没有达到误报预算的工作点")
            frozen_threshold = max(feasible, key=lambda row: (row["regular_recall"], -row["fp_per_image"]))["confidence"]
        mapped = {i: [dict(xyxy=row[:4].tolist(), confidence=float(row[4]), class_id=int(row[5]))
                      for row in array] for i, array in predictions.items()}
        metrics = evaluate(gt, mapped, dict(match_conf=config["score_threshold"], low_size=config["reference_size"],
                                            tiny_px=config["tiny_max_px"], match_iou=.5, max_det=config["max_det"]))
        summary[split] = dict(at_fixed_confidence=metrics,
                              at_frozen_budget=next(row for row in curve if row["confidence"] == frozen_threshold))
        save_json(folder / "metrics.json", summary[split])
        save_json(folder / "operating-curve.json", curve)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/yolo_training_pilot.json")
    parser.add_argument("--run", action="store_true", help="启动两组训练和独立小样本评价")
    args = parser.parse_args()
    config = read_json(args.config)
    weights, dataset, output, splits, metadata = validate(config)
    print(metadata, flush=True)
    if not args.run:
        return
    save_json(output / "preflight.json", dict(config=config, inputs=metadata))
    trained = {name: train_arm(name, close, config, weights, dataset, output, metadata)
               for name, close in config["arms"].items()}
    summary = {name: evaluate_arm(name, checkpoint, config, output, splits)
               for name, checkpoint in trained.items()}
    save_json(output / "pilot-summary.json", summary)
    print("PILOT_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
