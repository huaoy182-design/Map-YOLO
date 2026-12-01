"""用指定训练拆分微调官方 YOLO26n，记录用于对照的单一权重。"""

import argparse
from datetime import datetime
from pathlib import Path

from ultralytics import YOLO

from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json


def train(config):
    cfg = read_json(config)
    weights = ROOT / cfg["weights"]
    data = ROOT / cfg["data"]
    folder = ROOT / cfg["project"] / datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f")
    # data.yaml 由数据拆分工具创建，监控集也来自原训练集。
    if not weights.is_file() or not data.is_file():
        raise FileNotFoundError(f"缺少官方初始化权重或训练配置：{weights} | {data}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    args = {key: value for key, value in cfg.items() if key not in ("weights", "data", "project")}
    model = YOLO(str(weights), task="detect")
    model.train(data=str(data), project=str(folder.parent), name=folder.name, **args)
    # 训练轮数事先固定。统一使用最后一轮 checkpoint，避免按参数集效果挑选。
    trained = folder / "weights/last.pt"
    if not trained.is_file():
        raise FileNotFoundError(f"训练未产出最后一轮权重：{trained}")
    save_json(folder / "stage3_training.json", dict(config=cfg, init_sha256=sha256(weights),
              data_sha256=sha256(data), checkpoint=str(trained), checkpoint_sha256=sha256(trained)))
    return trained


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage3_train.json")
    print(f"共同检测器权重 {train(parser.parse_args().config)}")
