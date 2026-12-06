"""同一固定预算筛查六种训练变化，并保留失败与推迟的记录。"""

import gc
import math
import random

import torch
from ultralytics.cfg import DEFAULT_CFG_DICT

from run_yolo_training_pilot import evaluate_arm, train_arm, validate
from stage4_common import ROOT, read_json, save_json, sha256


def compare(candidate, baseline, protocol, budget):
    """两个独立拆分都必须守住误报与极小 AP 预算。"""
    effects = {}
    for split, row in candidate.items():
        reference = baseline[split]
        working = row["at_frozen_budget"]
        effects[split] = dict(
            recall_change=working["regular_recall"] - reference["at_frozen_budget"]["regular_recall"],
            tiny_ap_change=row["at_fixed_confidence"]["tiny"]["ap50_95"]
            - reference["at_fixed_confidence"]["tiny"]["ap50_95"],
            fp_per_image=working["fp_per_image"],
        )
    checks = dict(
        development_gain=effects["development"]["recall_change"] >= protocol["min_development_recall_gain"],
        parameter_no_regression=effects["parameters"]["recall_change"] >= 0,
        fp_budget=all(e["fp_per_image"] <= budget for e in effects.values()),
        tiny_preserved=all(e["tiny_ap_change"] >= -protocol["max_tiny_ap_drop"] for e in effects.values()),
    )
    return dict(effects=effects, checks=checks, decision="repeat" if all(checks.values()) else "reject_recipe")


def main():
    protocol = read_json(ROOT / "configs/yolo_frontier_screen.json")
    config = read_json(ROOT / protocol["pilot_config"])
    config["output"] = protocol["output"]
    weights, dataset, output, splits, inputs = validate(config)
    original = ROOT / protocol["baseline"]
    baseline_arm = original / "training/mosaic-throughout"
    audit = read_json(baseline_arm / "training.json")
    expected = {**config["train"], "close_mosaic": 0, "max_det": config["max_det"]}
    if (audit["inputs"] != inputs or audit["settings"] != expected
            or audit["checkpoint_sha256"] != sha256(baseline_arm / "weights/last.pt")):
        raise ValueError("历史对照的训练配置或签名与筛查不一致")
    baseline = read_json(original / "pilot-summary.json")["mosaic-throughout"]
    order = list(protocol["arms"])
    random.Random(config["train"]["seed"]).shuffle(order)
    save_json(output / "protocol-lock.json", dict(protocol=protocol, common=config, order=order, inputs=inputs))
    report = dict(baseline=baseline, arms={})
    for name in order:
        overrides = protocol["arms"][name]
        defaults = {**DEFAULT_CFG_DICT, **config["train"]}
        if sum(defaults[k] != v for k, v in overrides.items()) != 1:
            raise ValueError(f"实验臂必须恰好改变一个参数：{name}")
        candidate = {**config, "train": {**config["train"], **overrides}}
        try:
            checkpoint = train_arm(name, 0, candidate, weights, dataset, output, inputs)
            gc.collect()
            torch.cuda.empty_cache()
            result = evaluate_arm(name, checkpoint, candidate, output, splits)
            row = compare(result, baseline, protocol, config["fp_per_image_budget"])
            if not all(math.isfinite(effect["recall_change"]) for effect in row["effects"].values()):
                raise ValueError("评价中出现非有限召回值")
            report["arms"][name] = dict(metrics=result, **row)
        except (RuntimeError, ValueError, OSError) as exc:
            report["arms"][name] = dict(decision="incomplete", error=f"{type(exc).__name__}: {exc}")
        save_json(output / "screen-summary.json", report)
        print(f"SCREEN_DONE {name} {report['arms'][name]['decision']}", flush=True)
    if any(row["decision"] == "incomplete" for row in report["arms"].values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
