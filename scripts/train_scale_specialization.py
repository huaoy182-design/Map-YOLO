"""独立的尺度专项训练入口，沿用第四阶段模型与训练器。"""

import argparse
import gc
import random
import time
from pathlib import Path

import torch
from torch.nn.functional import interpolate

from stage4_common import ROOT, read_json, save_json, sha256
from stage4_prepare import link

from map_yolo.stage1_train import RecallConfig, RecallTrainer


OUT = ROOT / "runs/specialization"


class ScaleTrainer(RecallTrainer):
    """对整个批次模拟采样模糊，保留原输入坐标和宽高。"""

    degrade_p = 0.0
    degrade_range = (0.5, 0.85)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if random.random() < self.degrade_p:
            image = batch["img"]
            h, w = image.shape[-2:]
            factor = random.uniform(*self.degrade_range)
            coarse = interpolate(image, size=(round(h * factor), round(w * factor)), mode="area")
            batch["img"] = interpolate(coarse, size=(h, w), mode="bilinear", align_corners=False)
        return batch


def prepare(stage, settings, seed):
    """新目录只硬链接原图，复制标签，训练缓存与第四阶段隔离。"""
    base = ROOT / "runs/stage4/data/yolo"
    out = OUT / "data" / stage
    records = {}
    for split, limit in (("train", settings["images"]), ("val", settings["monitor"])):
        paths = sorted((base / "images" / split).glob("*.jpg"))
        chosen = random.Random(seed).sample(paths, limit)
        records[split] = []
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True, exist_ok=True)
        for path in chosen:
            image = out / "images" / split / path.name
            src_label = base / "labels" / split / path.with_suffix(".txt").name
            label = out / "labels" / split / src_label.name
            if not image.exists():
                link(path, image)
            if not label.exists():
                label.write_bytes(src_label.read_bytes())
            records[split].append(dict(file=path.name, label_sha256=sha256(label)))
        if {p.name for p in (out / "images" / split).glob("*.jpg")} != {p.name for p in chosen}:
            raise ValueError("已存在的实验样本与本次配置不同")
    original = read_json(base / "dataset.yaml")
    dataset = out / "dataset.yaml"
    save_json(dataset, dict(original, path=out.as_posix()))
    save_json(out / "manifest.json", records)
    return dataset


def train(cfg, stage, dataset, mode, side, threshold, structure=None):
    tag = f"{side}-{mode}-{threshold:g}" if mode != "uniform" else f"{side}-uniform"
    if structure is not None:
        tag += "-p3"
    root = OUT / "training" / stage
    folder = root / tag
    metadata = folder / "training.json"
    weights = ROOT / cfg["weights"]
    if metadata.exists():
        if read_json(metadata)["weight_sha256"] != sha256(folder / "weights/last.pt"):
            raise ValueError(f"权重与训练记录不一致：{tag}")
        return tag
    recall = RecallConfig(use_ignore_regions=True, env_p=cfg["env_p"], scale_mode=mode,
                          scale_threshold=threshold, scale_small_weight=cfg["small_weight"],
                          scale_sharpness=cfg["sharpness"])
    ScaleTrainer.recall_cfg = recall
    ScaleTrainer.degrade_p, ScaleTrainer.degrade_range = cfg["degrade_p"], cfg["degrade_range"]
    migration = {}
    ScaleTrainer.model_builder = None if structure is None else staticmethod(p3_builder(structure, migration))
    settings = dict(cfg["training"], epochs=cfg[stage]["epochs"], imgsz=side, seed=cfg["seed"], deterministic=True,
                    patience=0, plots=False, close_mosaic=0, device=0, cache=False, val=False)
    version = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0)}
    t0 = time.perf_counter()
    trainer = ScaleTrainer(overrides=dict(settings, model=str(weights), data=str(dataset), project=str(root),
                                          name=tag, exist_ok=True))
    trainer.train()
    last = folder / "weights/last.pt"
    save_json(metadata, dict(tag=tag, recall=recall.as_dict(), settings=settings, environment=version,
                             init_sha256=sha256(weights), weight_sha256=sha256(last),
                             dataset_manifest_sha256=sha256(dataset.parent / "manifest.json"),
                             structure=structure, migrated_weights=migration,
                             elapsed_seconds=time.perf_counter() - t0))
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    print(f"SCALE_DONE {stage} {tag}", flush=True)
    return tag


def p3_builder(structure, migration):
    """先迁移原权重，再独立替换 P3 子块，并核对其他层和输出步长。"""
    from ultralytics.models.yolo.detect import DetectionTrainer
    from map_yolo.dtab import convert_c3k2

    def build(trainer, cfg, weights):
        model = DetectionTrainer.get_model(trainer, cfg, weights, verbose=False)
        changed = tuple(f"model.{i}.m." for i in structure["layers"])
        for i in structure["layers"]:
            convert_c3k2(model.model[i])
        expected = weights.state_dict()
        actual = model.state_dict()
        outside = [key for key in expected if not key.startswith(changed)]
        identical = sum(key in actual and torch.equal(expected[key].cpu().to(actual[key].dtype), actual[key].cpu())
                        for key in outside)
        strides = [int(v) for v in model.stride.tolist()]
        if identical != len(outside) or strides != structure["expected_detection_strides"]:
            raise ValueError("P3 替换影响了非目标层权重或检测步长")
        migration.update(unchanged_tensors=identical, new_tensors=sum(k.startswith(changed) for k in actual),
                         strides=strides)
        return model

    return build


def jobs(cfg, stage, selection):
    if stage == "confirm":
        row = read_json(selection)
        return [(mode, size, tau) for size in cfg["sizes"]
                for mode, tau in (("uniform", 12), (row["mode"], row["threshold"]))]
    thresholds = [12] if stage == "smoke" else cfg["thresholds"]
    order = [(mode, cfg["screen_size"], tau) for mode in cfg["modes"] for tau in thresholds]
    order.append(("uniform", cfg["screen_size"], 12))
    random.Random(cfg["seed"]).shuffle(order)
    return order


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("smoke", "screen", "confirm"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/scale_specialization.json")
    parser.add_argument("--selection", type=Path, default=OUT / "screen-selection.json")
    parser.add_argument("--p3", type=Path, help="通过开发集门槛后，运行单变量 P3 消融")
    args = parser.parse_args()
    config = read_json(args.config)
    dataset = prepare(args.stage, config[args.stage], config["seed"])
    if args.p3:
        if args.stage != "confirm":
            raise ValueError("P3 消融须沿用确认阶段的训练预算")
        effects = read_json(OUT / "paired-effects.json")
        eligible = [s for s, v in effects.items() if v["passes_structure_gate"]]
        if not eligible:
            print("开发集未达到结构实验门槛")
            raise SystemExit(0)
        size = max(eligible, key=lambda s: effects[s]["development"]["difference"])
        row = read_json(args.selection)
        tag = train(config, "confirm", dataset, row["mode"], int(size), row["threshold"], read_json(args.p3))
        save_json(OUT / "p3-selection.json", dict(tag=tag, size=int(size), decision_on="development"))
        raise SystemExit(0)
    order = jobs(config, args.stage, args.selection)
    save_json(OUT / f"{args.stage}-order.json", order)
    for mode, side, threshold in order:
        train(config, args.stage, dataset, mode, side, threshold)
