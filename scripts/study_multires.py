"""合成信号、真实候选和冻结模型对照的实验入口。"""

import argparse
import csv
import gzip
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np

from stage4_common import ROOT, image_path, imread, load_split, read_json, save_json

from map_yolo.crop import union_area
from map_yolo.multires_sampling import make_response, select_windows
from map_yolo.visdrone import coco_split, effective_scales, load_frames, scene_id
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


OUT = ROOT / "runs/multiresolution"


def get_split(name, cfg):
    if name != "parameters":
        return load_split(name)
    path = OUT / "parameter-split.json"
    if not path.exists():
        split = read_json(ROOT / "runs/stage3/data/visdrone/splits.json")
        reserved = split["splits"]["reserved_train"]
        known = set().union(*(set(split["splits"][k]["groups"]) for k in
                              ("development", "train_monitor", "train_pilot", "official_val")))
        eligible = sorted(n for n in reserved["files"] if scene_id(n) not in known)
        names = set(random.Random(cfg["seed"]).sample(eligible, cfg["parameter_images"]))
        frames = [f for f in load_frames(Path(split["sources"]["train"]["image_root"]).parent, "train")
                  if f.image.name in names]
        if len(frames) != cfg["parameter_images"]:
            raise ValueError("预留参数集缺图")
        save_json(path, coco_split(frames))
    return read_json(path)


def records(gt):
    result = {im["id"]: [] for im in gt["images"]}
    clean, _, _ = prepare_visdrone_evaluation(gt, {}, category_id_map={k: k + 1 for k in range(10)})
    for ann in clean["annotations"]:
        if not ann["iscrowd"]:
            result[ann["image_id"]].append(ann)
    return result


def map_rect(box, from_shape, to_shape):
    h, w = from_shape[:2]
    oh, ow = to_shape[:2]
    x, y, bw, bh = box
    return (max(0, int(np.floor(x * ow / w))), max(0, int(np.floor(y * oh / h))),
            min(ow, int(np.ceil((x + bw) * ow / w))), min(oh, int(np.ceil((y + bh) * oh / h))))


def response_at(response, source_shape, bbox):
    """评价时测量真值内峰值及邻域稳健背景底噪。此函数不传给候选生成。"""
    x1, y1, x2, y2 = map_rect(bbox, source_shape, response.shape)
    r = max(2, x2 - x1, y2 - y1) * 2
    core = response[y1:y2, x1:x2]
    rim = np.concatenate((response[max(0, y1-r):y1, max(0, x1-r):x2+r].ravel(),
                          response[y2:y2+r, max(0, x1-r):x2+r].ravel(),
                          response[y1:y2, max(0, x1-r):x1].ravel(), response[y1:y2, x2:x2+r].ravel()))
    peak = float(core.max()) if core.size else 0.0
    median = float(np.median(rim)) if rim.size else 0.0
    mad = float(np.median(np.abs(rim.astype(float) - median))) if rim.size else 0.0
    return peak, median, (peak - median) / (1 + mad), float(np.quantile(rim, .95)) if rim.size else 0.0


def coverage(annotations, windows, frac):
    if not annotations or not windows:
        return np.zeros(len(annotations), dtype=bool)
    boxes = np.array([a["bbox"] for a in annotations], float)
    w = np.array(windows, float)
    bounds = boxes[:, :2] + boxes[:, 2:]
    wh = np.minimum(bounds[:, None, :], w[None, :, 2:]) - np.maximum(boxes[:, None, :2], w[None, :, :2])
    ratio = np.prod(wh.clip(0), axis=2) / np.prod(boxes[:, 2:], axis=1)[:, None]
    return ratio.max(axis=1) >= frac


def plans(cfg):
    low = cfg["low_size"]
    return ([dict(tag=f"rgb-{m}-{low}", method=m, size=low) for m in cfg["rgb_methods"]]
            + [dict(tag=f"rgb-area-{s}", method="area", size=s) for s in cfg["medium_sizes"]]
            + [dict(tag="native", method="area", size=None)]
            + [dict(tag=f"feature-{m}-{low}", method=m, size=low) for m in cfg["feature_methods"]])


def propose(image, job, cfg, soft_mask=None):
    response, times = make_response(image, job["method"], job["size"], cfg["blur_kernel"], cfg["top_k"])
    t0 = time.perf_counter()
    windows, candidates = select_windows(response, image.shape, limit=max(cfg["crop_budgets"]),
                                          side=cfg["crop_side"], cell=cfg["focus_cell_original_px"],
                                          suppress_iou=cfg["window_iou"], soft_mask=soft_mask,
                                          mask_factor=cfg["mask_score_factor"])
    times["select_ms"] = (time.perf_counter() - t0) * 1000
    return response, windows, candidates, times


def tiny_set(annotations, image, cfg):
    sx, sy = effective_scales(image["width"], image["height"], cfg["low_size"])
    return [a for a in annotations if a["bbox"][2] * sx * a["bbox"][3] * sy < cfg["tiny_px"] ** 2]


def synthetic(cfg):
    rng = np.random.default_rng(cfg["seed"])
    n = 96
    y, x = np.indices((n, n), dtype=float)
    fields = [np.full((n, n), 120.), 110 + 25 * np.sin(x * .2) + 8 * np.cos(y * .5),
              120 + rng.normal(0, 16, (n, n))]
    csv_path = OUT / "synthetic.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("texture", "side", "contrast", "color", "phase", "lattice_offset", "method", "longest", "peak", "rim_median",
                         "robust_contrast", "rim_p95", "localization_win"))
        for texture, field in enumerate(fields):
            for side in (1, 2, 3, 4, 6, 8):
                for contrast in (-24, 12, 40):
                    for color in ("neutral", "warm"):
                        for oi, (dx, dy) in enumerate(((0, 0), (1, 2), (2, 1), (3, 3))):
                            for phase in (0., .25, .5, .75):
                                xy = (44 + dx + phase, 45 + dy + (1 - phase) % 1)
                                # 同时改变亚像素偏移和采样格位置，以免某一种方法始终遇到最差相位。
                                ax = np.clip(np.minimum(x + 1, xy[0] + side) - np.maximum(x, xy[0]), 0, 1)
                                ay = np.clip(np.minimum(y + 1, xy[1] + side) - np.maximum(y, xy[1]), 0, 1)
                                color_gain = [1., 1., 1.] if color == "neutral" else [.2, .6, 1.6]
                                image = (field[..., None] + ((ax * ay * contrast)[..., None] * color_gain)).clip(0, 255).round().astype(np.uint8)
                                for dst in (12, 24, 48, 72):
                                    for method in (*cfg["rgb_methods"], *cfg["feature_methods"]):
                                        resp, _ = make_response(image, method, dst, cfg["blur_kernel"], cfg["top_k"])
                                        peak, base, contrast_n, background95 = response_at(resp, image.shape, (*xy, side, side))
                                        writer.writerow((texture, side, contrast, color, phase, oi, method, dst, peak, base,
                                                         contrast_n, background95, int(peak > background95)))


def localization(name, cfg, jobs=None):
    gt = get_split(name, cfg)
    anns = records(gt)
    jobs = jobs or plans(cfg)
    with gzip.open(OUT / f"localization-{name}.jsonl.gz", "wt", encoding="utf-8") as raw, \
            gzip.open(OUT / f"response-{name}.csv.gz", "wt", newline="", encoding="utf-8") as values:
        writer = csv.writer(values)
        writer.writerow(("image_id", "annotation_id", "tag", "actual_longest", "side_640", "min_side_640", "peak",
                         "rim_median", "robust_contrast", "rim_p95"))
        for j, im in enumerate(gt["images"], 1):
            image = imread(image_path(gt, im))
            sx, sy = effective_scales(im["width"], im["height"], cfg["low_size"])
            tiny = tiny_set(anns[im["id"]], im, cfg)
            for job in jobs:
                resp, wins, nr, timing = propose(image, job, cfg)
                cover = {str(b): sum(coverage(tiny, wins[:b], cfg["coverage_fraction"]))
                         for b in cfg["crop_budgets"]}
                row = dict(image_id=im["id"], tag=job["tag"], actual_longest=max(resp.shape),
                           native_longest=max(image.shape[:2]), tiny=len(tiny), windows=wins, candidate_count=nr,
                           n_covered={k: int(v) for k, v in cover.items()}, stages_ms=timing,
                           area={str(b): union_area(wins[:b]) / (im["width"] * im["height"]) for b in cfg["crop_budgets"]})
                raw.write(json.dumps(row) + "\n")
                for a in tiny:
                    w, h = a["bbox"][2] * sx, a["bbox"][3] * sy
                    writer.writerow((im["id"], a["id"], job["tag"], max(resp.shape), np.sqrt(w * h), min(w, h),
                                     *response_at(resp, image.shape, a["bbox"])))
            if j % 20 == 0:
                print(name, j, "/", len(gt["images"]), flush=True)


def summarize_localization(cfg, name):
    grouped = {}
    with gzip.open(OUT / f"localization-{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            grouped.setdefault(row["tag"], []).append(row)
    summaries = {}
    for tag, rows in grouped.items():
        totals = sum(r["tiny"] for r in rows)
        summaries[tag] = dict(images=len(rows), tiny=totals, actual_longest=sorted(set(r["actual_longest"] for r in rows)),
                              mean_candidates=float(np.mean([r["candidate_count"] for r in rows])),
                              median_ms=float(np.median([sum(r["stages_ms"].values()) for r in rows])),
                              budgets={str(b): dict(covered=sum(r["n_covered"][str(b)] for r in rows),
                                                    coverage=sum(r["n_covered"][str(b)] for r in rows) / totals,
                                                    area=float(np.mean([r["area"][str(b)] for r in rows])))
                                       for b in cfg["crop_budgets"]})
    save_json(OUT / f"localization-{name}.json", summaries)
    return summaries


def freeze(cfg):
    r = summarize_localization(cfg, "parameters")
    jobs = {j["tag"]: j for j in plans(cfg)}
    budget = str(cfg["budget_for_selection"])
    key = lambda k: (r[k]["budgets"][budget]["coverage"], -r[k]["median_ms"])
    a1, a2 = f"rgb-area-{cfg['low_size']}", "native"
    # 介于原图和低分辨率的各名义尺寸均保留，按参数集覆盖选取 B 和 C。
    b = max((f"rgb-area-{s}" for s in cfg["medium_sizes"]), key=key)
    c = max((f"feature-{m}-{cfg['low_size']}" for m in cfg["feature_methods"]), key=key)
    chosen = {branch: jobs[tag] for branch, tag in zip(("A1", "A2", "B", "C"), (a1, a2, b, c))}
    save_json(OUT / "frozen-branches.json", chosen)
    return chosen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("synthetic", "development", "parameters", "official_val"))
    args = parser.parse_args()
    cfg = read_json(ROOT / "configs/multi_resolution.json")
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    if args.stage == "synthetic":
        synthetic(cfg)
    else:
        selected = list(read_json(OUT / "frozen-branches.json").values()) if args.stage == "official_val" else None
        localization(args.stage, cfg, selected)
        summarize_localization(cfg, args.stage)
        if args.stage == "parameters":
            freeze(cfg)
