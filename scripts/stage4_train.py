"""第四阶段训练入口：一个 JSON 配置 = 一次训练。固定轮数，统一使用最后一轮权重（不按验证挑选）。"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, ROOT, read_json, save_json, sha256  # noqa: E402

DEFAULTS = dict(epochs=30, imgsz=640, batch=16, workers=4, device=0, seed=42, optimizer="AdamW", lr0=0.001,
                amp=True, deterministic=True, patience=0, plots=False, cache=False, close_mosaic=10,
                multi_scale=0.0, max_det=1000)


def build(cfg_path):
    from map_yolo.stage1_train import RecallConfig, RecallTrainer

    cfg = read_json(cfg_path)
    name = cfg["name"]
    folder = OUT / "training" / name
    if (folder / "stage4_training.json").exists():
        print(f"已完成：{folder}")
        return folder
    init = ROOT / cfg["init"]
    data = ROOT / cfg.get("data", "runs/stage4/data/yolo/dataset.yaml")
    args = {**DEFAULTS, **cfg.get("train", {})}
    recall = RecallConfig(**cfg.get("recall", {}))
    RecallTrainer.recall_cfg = recall
    RecallTrainer.model_builder = None  # 同一进程训练多个配置时不得沿用上一次的结构替换
    if cfg.get("structure"):
        from map_yolo.dtab import structure_builder
        RecallTrainer.model_builder = staticmethod(structure_builder(**cfg["structure"]))
    overrides = dict(model=str(init), data=str(data), project=str(folder.parent), name=name, exist_ok=True, **args)
    start = time.time()
    trainer = RecallTrainer(overrides=overrides)
    trainer.train()
    trained = folder / "weights/last.pt"
    if not trained.is_file():
        raise FileNotFoundError(trained)
    save_json(folder / "stage4_training.json", dict(
        config=cfg, ultralytics_args=args, recall=recall.as_dict(), init_sha256=sha256(init),
        data_sha256=sha256(data), checkpoint=str(trained), checkpoint_sha256=sha256(trained),
        wall_seconds=time.time() - start))
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("configs", nargs="+")
    for c in p.parse_args().configs:
        print(build(c))
