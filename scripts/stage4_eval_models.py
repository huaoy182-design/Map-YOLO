"""训练变体的统一评价：同一推理口径（同类 NMS IoU 0.7、conf≥0.001、最多 1000 框）、同一匹配规则。

输出每个模型在各拆分上的：工作点（0.25）分尺度召回/漏检/FP、等 FP 预算下的召回、整体 AP。
模型选择只看开发数据（parameters 为主、development 为辅）；official_val 只在全部配置冻结后统一跑一次。
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, ROOT, load_preds, load_split, predict_split, read_json, save_json, save_preds, sha256  # noqa: E402,E501
from stage4_evaluate import evaluate, flat_rows, save_objects, write_csv  # noqa: E402
from map_yolo.recall_metrics import false_positives, match_split, recall_at  # noqa: E402
from map_yolo.stage1 import Stage1Detector  # noqa: E402

BUDGETS = (5, 10, 20)
CONF_GRID = np.round(np.concatenate([np.arange(0.01, 0.1, 0.01), np.arange(0.1, 0.9, 0.025)]), 4).tolist()


def budget_recall(gt, preds, imgsz):
    objects, images = match_split(gt, preds, input_size=imgsz)
    out = {}
    curve = []
    for c in CONF_GRID:
        fp = false_positives(images, c, "any")["fp_per_image"]
        curve.append((c, fp, recall_at(objects, c, lo=24, mode="any")["recall"],
                      recall_at(objects, c, lo=48, mode="any")["recall"],
                      recall_at(objects, c, lo=12, hi=24, mode="any")["recall"],
                      recall_at(objects, c, hi=12, mode="any")["recall"]))
    for b in BUDGETS:
        ok = [r for r in curve if r[1] <= b]
        best = max(ok, key=lambda r: r[2]) if ok else None
        out[b] = None if best is None else dict(conf=best[0], fp_per_image=best[1], regular_plus=best[2],
                                                large=best[3], small=best[4], tiny=best[5])
    return out, curve


def main(a):
    jobs = read_json(a.jobs)
    rows, summary = [], {}
    out_root = OUT / "models"
    for job in jobs:
        tag, w, R = job["tag"], ROOT / job["weights"], job["imgsz"]
        if not w.exists() or (job["weights"].startswith("runs/stage4/training") and
                              not (w.parent.parent / "stage4_training.json").exists()):
            raise FileNotFoundError(f"{tag} 缺少已完成的训练权重：{w}")
        weights_hash = sha256(w)
        folder = out_root / tag
        folder.mkdir(parents=True, exist_ok=True)
        det = None
        for split in a.splits:
            path = folder / f"{split}-{R}.pkl.gz"
            evaluation = folder / f"evaluation-{split}-{R}.json"
            gt = load_split(split)
            if path.exists() and evaluation.exists() and read_json(evaluation)["weights_sha256"] != weights_hash:
                raise ValueError(f"{path} 对应不同权重，请使用新实验名称")
            if not path.exists():
                det = det or Stage1Detector(w, R)
                save_preds(path, predict_split(det, gt, conf=0.001, iou=0.7, max_det=1000))
            preds = load_preds(path)
            if set(preds) != {image["id"] for image in gt["images"]}:
                raise ValueError(f"{path} 的预测与拆分图像不一致")
            res, objects, _ = evaluate(gt, preds, R)
            res["budgets"], res["budget_curve"] = budget_recall(gt, preds, R)
            res["weights_sha256"] = weights_hash
            save_objects(folder / f"objects-{split}-{R}.jsonl.gz", objects)
            save_json(evaluation, res)
            summary.setdefault(tag, {})[split] = res
            rows += [dict(r, **{f"budget{b}_regular_plus": (res["budgets"][b] or {}).get("regular_plus")
                                for b in BUDGETS}) for r in flat_rows(tag, split, R, res)]
            g = res["confs"]["0.25"]["groups"]
            print(tag, split, R, "AP %.4f" % res["ap"]["ap50_95"],
                  "large %.4f regular %.4f small %.4f tiny %.4f" % tuple(
                      g[k]["any"]["recall"] for k in ("large", "regular", "small", "tiny")),
                  "FP/img %.2f" % res["confs"]["0.25"]["fp_any"]["fp_per_image"],
                  "R+@10FP", (res["budgets"][10] or {}).get("regular_plus"), flush=True)
        del det
    if rows:
        name = Path(a.jobs).stem + "-" + "_".join(a.splits)
        write_csv(out_root / f"{name}.csv", rows)
        save_json(out_root / f"{name}.json", {k: {s: {kk: vv for kk, vv in v.items() if kk != "budget_curve"}
                                                   for s, v in d.items()} for k, d in summary.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs")
    p.add_argument("--splits", nargs="+", default=["parameters", "development"])
    main(p.parse_args())
