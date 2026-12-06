"""在参数集冻结容量对比阈值，并按同一工作点比较极小目标屏蔽实验。"""

import argparse
from pathlib import Path

from stage4_common import OUT, ROOT, load_preds, load_split, read_json, save_json
from stage4_threshold import score
from map_yolo.corruptions import KINDS


SPLITS = ("parameters", "development", "official_val")


def evaluate_capacity():
    rows = {}
    for name in ("C_n", "C_s", "C_m"):
        folder = OUT / "models" / f"{name}@512"
        reports = {s: read_json(folder / f"evaluation-{s}-512.json") for s in SPLITS}
        conf = reports["parameters"]["budgets"]["10"]["conf"]
        rows[name] = {s: score(load_split(s), load_preds(folder / f"{s}-512.pkl.gz"), 512, conf, conf)
                      for s in SPLITS}
    return rows


def evaluate_tiny_assignment(cfg):
    operating = cfg["interface"]["operating"]
    if operating["split_px"] != 24:
        raise ValueError("比较沿用已冻结的 24 px 分档")
    rows = {}
    for name in ("T9_envF", "T10_tiny_assignment"):
        folder = OUT / "models" / f"{name}@512"
        rows[name] = {s: score(load_split(s), load_preds(folder / f"{s}-512.pkl.gz"), 512,
                               operating["tau_large"], operating["tau_small"]) for s in SPLITS}
    return rows


def evaluate_operating_robustness():
    profiles = (("T9_envF", "stage1_operating_point.json"),
                ("T10_tiny_assignment", "stage1_corrected_operating_point.json"))
    splits = {name: load_split(name) for name in ("parameters", "official_val")}
    rows = {}
    for tag, file in profiles:
        cfg = read_json(ROOT / "configs/stage4" / file)
        rule = cfg["interface"]["operating"]
        folder = OUT / "robustness" / f"{tag}-512"
        rows[tag] = {s: {name: score(gt, load_preds(folder / f"{s}-{name}.pkl.gz"), cfg["imgsz"],
                                    rule["tau_large"], rule["tau_small"]) for name in ("clean", *KINDS)}
                     for s, gt in splits.items()}
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("capacity", "tiny_assignment", "operating_robustness"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = read_json(ROOT / "configs/stage4/stage1_operating_point.json")
    tasks = dict(capacity=evaluate_capacity, tiny_assignment=lambda: evaluate_tiny_assignment(cfg),
                 operating_robustness=evaluate_operating_robustness)
    comparison = tasks[args.group]()
    path = args.output or OUT / "models" / f"frozen-{args.group}.json"
    save_json(path, comparison)
    print(path)
