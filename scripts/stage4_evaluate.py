"""第四阶段离线评价：读取低阈值原始预测，计算各阈值下的分尺度召回、漏检、FP 与整体 AP。

尺度以第三阶段统一的“全图 640 参考等效边长”（ref_side）分桶，另记录在实际输入上的等效边长。
"""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import load_preds, load_split, save_json  # noqa: E402
from map_yolo.recall_metrics import coco_ap, false_positives, match_split, recall_at, size_table  # noqa: E402

CONFS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
GROUPS = dict(tiny=(0, 12), small=(12, 24), regular=(24, 48), large=(48, float("inf")),
              regular_plus=(24, float("inf")), non_tiny=(12, float("inf")), all=(0, float("inf")))


def evaluate(gt, preds, input_size, confs=CONFS, with_ap=True, where=None):
    objects, images = match_split(gt, preds, input_size=input_size)
    if where is not None:
        objects = [o for o in objects if where(o)]
    out = dict(images=len(images), confs={})
    for c in confs:
        row = dict(fp_any=false_positives(images, c, "any"), fp_cls=false_positives(images, c, "cls"), groups={})
        for g, (lo, hi) in GROUPS.items():
            row["groups"][g] = dict(any=recall_at(objects, c, lo=lo, hi=hi, mode="any"),
                                    cls=recall_at(objects, c, lo=lo, hi=hi, mode="cls"))
        row["size_table"] = size_table(objects, c)
        out["confs"][str(c)] = row
    if with_ap:
        out["ap"] = coco_ap(gt, preds, max_det=500)
    return out, objects, images


def save_objects(path, objects):
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for o in objects:
            f.write(json.dumps(o) + "\n")


def flat_rows(tag, split, res, summary):
    rows = []
    for c, r in summary["confs"].items():
        row = dict(tag=tag, split=split, imgsz=res, conf=float(c), fp_per_image=r["fp_any"]["fp_per_image"],
                   precision_any=r["fp_any"]["precision"], precision_cls=r["fp_cls"]["precision"],
                   ap50=summary.get("ap", {}).get("ap50"), ap50_95=summary.get("ap", {}).get("ap50_95"))
        for g, v in r["groups"].items():
            row[f"{g}_gt"] = v["any"]["gt"]
            row[f"{g}_recall_any"] = v["any"]["recall"]
            row[f"{g}_miss_any"] = v["any"]["miss"]
            row[f"{g}_recall_cls"] = v["cls"]["recall"]
            row[f"{g}_miss_cls"] = v["cls"]["miss"]
        rows.append(row)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(a):
    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    rows, summaries = [], {}
    for split in a.splits or cfg["splits"]:
        gt = load_split(split)
        for R in cfg["resolutions"]:
            path = run / f"{split}-{R}.pkl.gz"
            if not path.exists():
                continue
            summary, objects, _ = evaluate(gt, load_preds(path), R)
            save_objects(run / f"objects-{split}-{R}.jsonl.gz", objects)
            summaries[f"{split}-{R}"] = summary
            rows += flat_rows(run.name, split, R, summary)
            g = summary["confs"]["0.25"]["groups"]
            print(split, R, "AP", round(summary["ap"]["ap50_95"], 4),
                  {k: round(g[k]["any"]["recall"] or 0, 4) for k in ("tiny", "small", "regular", "large")},
                  flush=True)
    save_json(run / "evaluation.json", summaries)
    write_csv(run / "evaluation.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--splits", nargs="*")
    main(p.parse_args())
