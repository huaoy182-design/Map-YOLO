"""任务 C：复杂环境鲁棒性评价。

1. 合成扰动（固定强度 0.8，按图像编号固定种子）：低光照、阴影、雾霾、运动模糊、噪声、低对比度、部分遮挡。
   部分遮挡在评价时借助真值框放置遮挡块（只用于构造评价图像，推理不读取标注）。
2. 自然条件：按图像亮度划分夜间/低照度子集（阈值由开发与参数拆分的无标注亮度分布确定），
   以及 VisDrone 标注自带的遮挡等级（0 无、1 部分、2 严重）分组的召回。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, load_preds, load_split, predict_split, save_json, save_preds, sha256, stamp  # noqa: E402
from map_yolo.corruptions import KINDS, corrupt_eval  # noqa: E402
from map_yolo.recall_metrics import false_positives, match_split, recall_at  # noqa: E402
from map_yolo.stage1 import Stage1Detector  # noqa: E402

GROUPS = dict(regular_plus=(24, float("inf")), large=(48, float("inf")), regular=(24, 48), small=(12, 24),
              tiny=(0, 12))


def boxes_for(gt):
    out = {}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        out.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    return out


def summarize(objects, images, confs, where=None):
    res = {}
    for c in confs:
        row = dict(fp_per_image=false_positives(images, c, "any")["fp_per_image"])
        for g, (lo, hi) in GROUPS.items():
            r = recall_at(objects, c, lo=lo, hi=hi, mode="any", where=where)
            row[g] = r["recall"]
            row[g + "_miss"] = r["miss"]
            row[g + "_gt"] = r["gt"]
            row[g + "_cls"] = recall_at(objects, c, lo=lo, hi=hi, mode="cls", where=where)["recall"]
        res[str(c)] = row
    return res


def main(a):
    run = Path(a.run) if a.run else OUT / "robustness" / f"{a.tag}-{a.imgsz}-{stamp()}"
    run.mkdir(parents=True, exist_ok=True)
    save_json(run / "config.json", dict(weights=a.weights, weights_sha256=sha256(a.weights), imgsz=a.imgsz,
                                        splits=a.splits, kinds=["clean", *KINDS], severity=a.severity,
                                        conf=0.001, iou=0.7, max_det=1000, mode="nms"))
    det = Stage1Detector(a.weights, a.imgsz)
    summary = {}
    for split in a.splits:
        gt = load_split(split)
        gboxes = boxes_for(gt)
        for kind in ["clean", *KINDS]:
            path = run / f"{split}-{kind}.pkl.gz"
            if not path.exists():
                tf = None if kind == "clean" else (
                    lambda img, im, k=kind: corrupt_eval(img, k, im["id"], a.severity, gboxes.get(im["id"], [])))
                save_preds(path, predict_split(det, gt, transform=tf, conf=0.001, iou=0.7, max_det=1000))
            objects, images = match_split(gt, load_preds(path), input_size=a.imgsz)
            summary.setdefault(split, {})[kind] = summarize(objects, images, a.confs)
            if kind == "clean":
                for level in (0, 1, 2):
                    summary[split][f"natural_occlusion_{level}"] = summarize(
                        objects, images, a.confs, where=lambda o, lv=level: o["occlusion"] == lv)
                if a.lowlight_ids:
                    ids = set(load_split_ids(a.lowlight_ids, split))
                    sub = {k: v for k, v in images.items() if k in ids}
                    summary[split]["natural_lowlight"] = summarize(
                        [o for o in objects if o["image_id"] in ids], sub, a.confs)
                    summary[split]["natural_lowlight"]["image_count"] = len(sub)
            r = summary[split][kind][str(a.confs[0])]
            print(split, kind, {g: round(r[g] or 0, 4) for g in ("large", "regular", "small")},
                  round(r["fp_per_image"], 2), flush=True)
            save_json(run / "summary.json", summary)
    print(run)


def load_split_ids(path, split):
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))["low_light_image_ids"].get(split, [])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--tag", default="model")
    p.add_argument("--run")
    p.add_argument("--splits", nargs="+", default=["parameters"])
    p.add_argument("--severity", type=float, default=0.8)
    p.add_argument("--confs", type=float, nargs="+", default=[0.25, 0.1, 0.05])
    p.add_argument("--lowlight-ids", help="stage4_lowlight.py 生成的低照度图像清单")
    main(p.parse_args())
