"""尺度感知双阈值：按预测框在 640 参考尺度上的等效边长分两档设置置信度阈值（只用模型输出）。

τ_L 作用于预测边长 ≥24 px 的框，τ_S 作用于其余框。网格在 parameters 上搜索：
每图类别无关 FP ≤ 预算时，最大化 ref≥24 真值的类别无关召回；冻结后在其他拆分上报告。
"""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import load_preds, load_split, save_json  # noqa: E402
from map_yolo.recall_metrics import false_positives, match_split, recall_at  # noqa: E402
from map_yolo.visdrone import effective_scales  # noqa: E402

GRID = (0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


def filt(gt, preds, tl, ts, split_px=24):
    sizes = {im["id"]: (im["width"], im["height"]) for im in gt["images"]}
    out = {}
    for k, p in preds.items():
        sx, sy = effective_scales(*sizes[k], 640)
        side = np.sqrt((p[:, 2] - p[:, 0]) * sx * (p[:, 3] - p[:, 1]) * sy)
        keep = np.where(side >= split_px, p[:, 4] >= tl, p[:, 4] >= ts)
        out[k] = p[keep]
    return out


def score(gt, preds, imgsz, tl, ts):
    objects, images = match_split(gt, filt(gt, preds, tl, ts), input_size=imgsz)
    fp = false_positives(images, 0.0, "any")
    row = dict(tau_large=tl, tau_small=ts, fp_per_image=fp["fp_per_image"], precision=fp["precision"])
    for g, lo, hi in (("regular_plus", 24, np.inf), ("large", 48, np.inf), ("regular", 24, 48),
                      ("small", 12, 24), ("tiny", 0, 12)):
        r = recall_at(objects, 0.0, lo=lo, hi=hi, mode="any")
        row[g] = r["recall"]
        row[g + "_miss"] = r["miss"]
        row[g + "_cls"] = recall_at(objects, 0.0, lo=lo, hi=hi, mode="cls")["recall"]
    return row


def main(a):
    gt = load_split("parameters")
    preds = load_preds(a.param_preds)
    rows = [score(gt, preds, a.imgsz, tl, ts) for tl, ts in itertools.product(GRID, GRID)]
    out = dict(grid=rows, chosen={})
    for b in a.budgets:
        ok = [r for r in rows if r["fp_per_image"] <= b]
        best = max(ok, key=lambda r: (r["regular_plus"], -r["fp_per_image"]))
        single = max((r for r in ok if r["tau_large"] == r["tau_small"]), key=lambda r: r["regular_plus"])
        out["chosen"][b] = dict(two=best, single=single)
        print("budget", b, "two", best["tau_large"], best["tau_small"], round(best["regular_plus"], 4),
              round(best["fp_per_image"], 2), "| single", single["tau_large"], round(single["regular_plus"], 4))
    for split, path in zip(a.eval_splits, a.eval_preds):
        g, p = load_split(split), load_preds(path)
        for b, c in out["chosen"].items():
            for name in ("two", "single"):
                r = score(g, p, a.imgsz, c[name]["tau_large"], c[name]["tau_small"])
                c[f"{name}_{split}"] = r
                print(split, b, name, round(r["regular_plus"], 4), round(r["large"], 4), round(r["fp_per_image"], 2))
    save_json(a.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--param-preds", required=True)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--budgets", type=float, nargs="+", default=[5, 10, 20])
    p.add_argument("--eval-splits", nargs="*", default=[])
    p.add_argument("--eval-preds", nargs="*", default=[])
    p.add_argument("--output", required=True)
    main(p.parse_args())
