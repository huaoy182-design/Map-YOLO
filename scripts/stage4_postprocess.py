"""任务 D：同一权重、同一输入尺寸下比较后处理策略对召回与误检的影响。

每个策略保存 conf≥0.001 的原始预测，离线扫描置信度阈值，比较“每图 FP 相同”时的常规/大目标召回，
避免不同策略分数分布不同带来的阈值偏差。另记录各策略的后处理耗时。
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import (OUT, image_path, load_preds, load_split, predict_split, save_json,  # noqa: E402
                           save_preds, sha256, stamp, time_detector)
from map_yolo.recall_metrics import false_positives, match_split, recall_at  # noqa: E402
from map_yolo.stage1 import Stage1Detector  # noqa: E402

STRATEGIES = {
    "nms_iou0.5": dict(mode="nms", iou=0.5, max_det=1000),
    "nms_iou0.6": dict(mode="nms", iou=0.6, max_det=1000),
    "nms_iou0.7": dict(mode="nms", iou=0.7, max_det=1000),
    "nms_iou0.8": dict(mode="nms", iou=0.8, max_det=1000),
    "nms_iou0.7_max300": dict(mode="nms", iou=0.7, max_det=300),
    "nms_iou0.7_max100": dict(mode="nms", iou=0.7, max_det=100),
    "agnostic_iou0.7": dict(mode="agnostic", iou=0.7, max_det=1000),
    "soft_sigma0.5": dict(mode="soft", iou=0.7, max_det=1000, sigma=0.5),
    "objectness_iou0.7": dict(mode="objectness", iou=0.7, max_det=1000),
    "e2e_max300": dict(mode="e2e", max_det=300),
    "e2e_max1000": dict(mode="e2e", max_det=1000),
}
FP_BUDGETS = (2, 5, 10, 20, 40)
GROUPS = dict(regular_plus=(24, float("inf")), large=(48, float("inf")), regular=(24, 48),
              small=(12, 24), tiny=(0, 12))


def curve(objects, images, confs):
    rows = []
    for c in confs:
        fp = false_positives(images, c, "any")
        row = dict(conf=c, fp_per_image=fp["fp_per_image"], precision=fp["precision"])
        for g, (lo, hi) in GROUPS.items():
            row[g] = recall_at(objects, c, lo=lo, hi=hi, mode="any")["recall"]
            row[g + "_cls"] = recall_at(objects, c, lo=lo, hi=hi, mode="cls")["recall"]
        rows.append(row)
    return rows


def at_budget(rows, budget):
    """每图 FP 不超过预算时各组的最大召回（阈值在给定拆分上扫描得到）。"""
    ok = [r for r in rows if r["fp_per_image"] <= budget]
    if not ok:
        return None
    best = max(ok, key=lambda r: (r["regular_plus"] or 0))
    return best


def main(a):
    run = Path(a.run) if a.run else OUT / "postprocess" / f"{a.tag}-{a.imgsz}-{stamp()}"
    run.mkdir(parents=True, exist_ok=True)
    names = a.strategies or list(STRATEGIES)
    save_json(run / "config.json", dict(weights=a.weights, weights_sha256=sha256(a.weights), imgsz=a.imgsz,
                                        splits=a.splits, strategies={k: STRATEGIES[k] for k in names}))
    confs = np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.9, 0.025)]), 4).tolist()
    summary = {}
    det = {False: Stage1Detector(a.weights, a.imgsz), True: Stage1Detector(a.weights, a.imgsz, e2e=True)}
    timing_gt = load_split("official_val")
    files = [image_path(timing_gt, im) for im in random.Random(42).sample(timing_gt["images"], 20)]
    for name in names:
        kw = dict(STRATEGIES[name])
        d = det[kw["mode"] == "e2e"]
        for split in a.splits:
            path = run / f"{split}-{name}.pkl.gz"
            if not path.exists():
                save_preds(path, predict_split(d, load_split(split), conf=0.001, **kw))
            objects, images = match_split(load_split(split), load_preds(path), input_size=a.imgsz)
            rows = curve(objects, images, confs)
            summary.setdefault(name, {})[split] = dict(curve=rows, budgets={b: at_budget(rows, b) for b in FP_BUDGETS})
        t, _ = time_detector(d, files, repeats=1, warmup=2, conf=a.timing_conf, **kw)
        summary[name]["timing"] = t
        print(name, {s: {b: round((v or {}).get("regular_plus") or 0, 4) for b, v in summary[name][s]["budgets"].items()}
                     for s in a.splits}, round(t["postprocess_median_ms"], 2), flush=True)
        save_json(run / "summary.json", summary)
    print(run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--tag", default="model")
    p.add_argument("--run")
    p.add_argument("--splits", nargs="+", default=["parameters"])
    p.add_argument("--strategies", nargs="*")
    p.add_argument("--timing-conf", type=float, default=0.05)
    main(p.parse_args())
