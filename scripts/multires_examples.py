"""从已冻结的验证预测挑选一例补检成功与一例覆盖后仍漏检的图。"""

import cv2
import numpy as np

from run_multires_detection import merge, read_records
from stage4_common import ROOT, image_path, imread, load_split, read_json, save_json
from study_multires import OUT, coverage, records, tiny_set

from map_yolo.ranked_regions import centered_window


def rectangle(image, box, color, width=2):
    x1, y1, x2, y2 = [round(v) for v in box]
    cv2.rectangle(image, (x1, y1), (x2, y2), color, width)


def compose(image, windows, target, predictions, path):
    x, y, w, h = target["bbox"]
    box = (x, y, x + w, y + h)
    full = image.copy()
    for win in windows:
        rectangle(full, win, (35, 170, 250), 3)
    rectangle(full, box, (80, 70, 255), 4)
    cx, cy = round(x + w / 2), round(y + h / 2)
    l, t, r, b = centered_window((cx, cy, cx, cy), full.shape, 170)
    zoom = image[t:b, l:r].copy()
    rectangle(zoom, (x-l, y-t, x+w-l, y+h-t), (80, 70, 255), 1)
    for d in predictions:
        a1, b1, a2, b2 = d["xyxy"]
        if min(a2, r) > max(a1, l) and min(b2, b) > max(b1, t):
            rectangle(zoom, (a1-l, b1-t, a2-l, b2-t), (65, 230, 75), 1)
    display_width = round(full.shape[1] * 450 / full.shape[0])
    image_top = cv2.resize(full, (display_width, 450), interpolation=cv2.INTER_AREA)
    image_zoom = cv2.resize(zoom, (450, 450), interpolation=cv2.INTER_NEAREST)
    result = np.concatenate((image_top, image_zoom), axis=1)
    success, encoded = cv2.imencode(".jpg", result)
    if not success:
        raise OSError(path)
    encoded.tofile(str(path))


def main():
    cfg = read_json(ROOT / "configs/multi_resolution.json")
    gt = load_split("official_val")
    anns = records(gt)
    lookup = {im["id"]: im for im in gt["images"]}
    metrics = read_json(OUT / "detection-official_val.json")["methods"]
    # 案例基于四窗组。该选择仅用于报告示例，不修改任何实验设置。
    branch = max((key for key in metrics if key.endswith("-4")), key=lambda key: metrics[key]["tiny"]["ap50_95"])
    branch_name = branch.split("-")[0]
    a = set(metrics["base-0"]["tiny_ids"])
    b = set(metrics[branch]["tiny_ids"])
    base = {r["image_id"]: r["predictions"] for r in read_records(OUT / "raw-official_val-base.jsonl.gz")}
    output = OUT / "cases"
    output.mkdir(exist_ok=True)
    saved = {}
    for row in read_records(OUT / f"raw-official_val-{branch_name}.jsonl.gz"):
        iid = row["image_id"]
        im = lookup[iid]
        tiny = tiny_set(anns[iid], im, cfg)
        boxes = row["windows"][:4]
        selected = coverage(tiny, boxes, cfg["coverage_fraction"])
        for ann, covered in zip(tiny, selected):
            if ann["id"] in a or not covered:
                continue
            label = "recovered" if ann["id"] in b else "covered_miss"
            if label in saved:
                continue
            pred = [d for d in merge(base[iid], row["local"][:4], cfg) if d["confidence"] >= cfg["match_conf"]]
            compose(imread(image_path(gt, im)), boxes, ann, pred, output / f"{label}.jpg")
            saved[label] = dict(image=im["file_name"], annotation=ann, windows=boxes,
                                model_branch=branch, image_id=iid)
        if len(saved) == 2:
            break
    save_json(output / "cases.json", saved)


if __name__ == "__main__":
    main()
