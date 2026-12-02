"""失败案例可视化：选出常规及较大目标漏检最多的图像，标出漏检（红）、检出（绿）、误检（黄）。

真值只用于离线绘图。默认工作点 0.25，类别无关 IoU 0.5。
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import image_path, imread, load_preds, load_split, save_json  # noqa: E402
from map_yolo.recall_metrics import match_split  # noqa: E402
from map_yolo.visdrone import CLASS_NAMES  # noqa: E402


def main(a):
    gt = load_split(a.split)
    preds = load_preds(a.preds)
    objects, images = match_split(gt, preds, input_size=a.imgsz)
    anns = {x["id"]: x for x in gt["annotations"]}
    by_img = {}
    for o in objects:
        by_img.setdefault(o["image_id"], []).append(o)
    miss = {k: [o for o in v if o["ref_side"] >= 24 and (o["conf_any"] is None or o["conf_any"] < a.conf)]
            for k, v in by_img.items()}
    order = sorted(miss, key=lambda k: -len(miss[k]))[:a.top]
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=True)
    records = []
    meta = {im["id"]: im for im in gt["images"]}
    for k in order:
        im = meta[k]
        img = imread(image_path(gt, im))
        v = images[k]
        sel = v["scores"] >= a.conf
        for box, st, c in zip(v["boxes"][sel], v["state_any"][sel], v["classes"][sel]):
            color = (0, 200, 0) if st == 1 else (0, 220, 255) if st == 0 else (160, 160, 160)
            cv2.rectangle(img, tuple(int(x) for x in box[:2]), tuple(int(x) for x in box[2:]), color, 1)
        rows = []
        for o in miss[k]:
            x, y, w, h = anns[o["annotation_id"]]["bbox"]
            cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 0, 255), 2)
            label = f"{CLASS_NAMES[o['category_id'] - 1]} {o['ref_side']:.0f}px iou{o['best_iou_any']:.2f}"
            cv2.putText(img, label, (int(x), max(10, int(y) - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            rows.append(dict(annotation_id=o["annotation_id"], category=CLASS_NAMES[o["category_id"] - 1],
                             ref_side=o["ref_side"], occlusion=o["occlusion"], truncation=o["truncation"],
                             best_iou_any_low_conf=o["best_iou_any"], matched_conf_any=o["conf_any"]))
        name = out / f"{Path(im['file_name']).stem}.jpg"
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        buf.tofile(str(name))
        records.append(dict(image=im["file_name"], missed_regular_plus=rows))
    # 汇总全部漏检的原因分布
    all_miss = [o for v in miss.values() for o in v]
    reasons = dict(
        total=len(all_miss),
        low_conf_but_localized=sum(1 for o in all_miss if o["conf_any"] is not None),
        localized_iou50_at_low_conf=sum(1 for o in all_miss if o["best_iou_any"] >= 0.5),
        poorly_localized=sum(1 for o in all_miss if o["best_iou_any"] < 0.5),
        occlusion_hist={lv: sum(1 for o in all_miss if o["occlusion"] == lv) for lv in (0, 1, 2)},
        truncation_hist={lv: sum(1 for o in all_miss if o["truncation"] == lv) for lv in (0, 1)},
        by_category={n: sum(1 for o in all_miss if o["category_id"] == i + 1) for i, n in enumerate(CLASS_NAMES)})
    save_json(out / "cases.json", dict(conf=a.conf, imgsz=a.imgsz, reasons=reasons, cases=records))
    print(json.dumps(reasons, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--preds", required=True)
    p.add_argument("--split", default="official_val")
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--top", type=int, default=8)
    p.add_argument("--output", required=True)
    main(p.parse_args())
