"""尺度专项共同评价。参数集选工作点，正式集只应用已冻结的阈值。"""

import argparse
import random
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
import torch

from stage4_common import ROOT, image_path, imread, load_preds, load_split, predict_split, read_json, save_json, save_preds, time_detector
from evaluate_stage3_benchmark import _fast_ap
from map_yolo.corruptions import KINDS, corrupt_eval
from map_yolo.evaluation import _Labels, _partition_predictions
from map_yolo.recall_metrics import false_positives, match_split, recall_at
from map_yolo.scale_metrics import _ap_stats, _bin_edges, _create_coco, _evaluate, _point_stats
from map_yolo.stage1 import Stage1Detector
from map_yolo.visdrone import effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


OUT = ROOT / "runs/specialization"
CONF_GRID = (.01, .025, .05, .075, .1, .125, .15, .175, .2, .25, .3, .35, .4, .5, .6, .75, .9)
EDGES = (0, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64)


def band_evaluation(gt, preds, imgsz, conf, threshold):
    low = {i: [dict(xyxy=row[:4].tolist(), confidence=float(row[4]), class_id=int(row[5])) for row in arr]
           for i, arr in preds.items()}
    at_work = {i: [d for d in ds if d["confidence"] >= conf] for i, ds in low.items()}
    clean, mapped, _ = prepare_visdrone_evaluation(gt, {"work": at_work, "ap": low},
                                                  category_id_map={k: k + 1 for k in range(10)})
    labels = _Labels(clean)
    scales = {i: effective_scales(w, h, imgsz) for i, (w, h) in labels.sizes.items()}
    work, _ = _partition_predictions(labels, mapped["work"], None)
    all_scores, _ = _partition_predictions(labels, mapped["ap"], None)
    bands = [[0, float("inf")], *_bin_edges(EDGES), [0, np.nextafter(threshold ** 2, -np.inf)],
             [threshold ** 2, np.inf]]
    with redirect_stdout(StringIO()):
        truth = _create_coco(labels, scales)
        operating = _evaluate(truth, work, scales, bands, [.5], 500, ap=False)
        ap = _fast_ap(truth, all_scores, scales, bands, 500)
    return [{**_point_stats(operating, band), **_ap_stats(ap, i)} for i, band in enumerate(bands)]


def reference_stats(objects, images, conf, ref_threshold):
    return dict(conf=conf, fp_per_image=false_positives(images, conf, "any")["fp_per_image"],
                **{f"{name}_{mode}": recall_at(objects, conf, lo=lo, hi=hi, mode=mode)
                   for name, lo, hi in (("large", ref_threshold, np.inf), ("small", 0, ref_threshold))
                   for mode in ("cls", "any")})


def load_or_run(folder, split, det, gt):
    cache = folder / f"{split}.pkl.gz"
    if not cache.exists():
        save_preds(cache, predict_split(det, gt, conf=.001, max_det=500))
    result = load_preds(cache)
    if set(result) != {im["id"] for im in gt["images"]}:
        raise ValueError(f"原始预测缺图：{cache}")
    return result


def evaluation(stage, cfg, only=None):
    params = load_split("parameters")
    official = load_split("official_val") if stage == "confirm" else None
    development = load_split("development") if official is not None else None
    aggregate = OUT / f"{stage}-evaluation.json"
    rows = [r for r in read_json(aggregate) if r["tag"] != only] if only and aggregate.exists() else []
    for f in sorted((OUT / "training" / stage).glob("*/training.json")):
        m = read_json(f)
        tag, imgsz, threshold = m["tag"], m["settings"]["imgsz"], m["recall"]["scale_threshold"]
        if only is not None and tag != only:
            continue
        tested_threshold = read_json(OUT / "screen-selection.json")["threshold"] if stage == "confirm" else threshold
        folder = OUT / "evaluation" / stage / tag
        if stage == "confirm":
            torch.cuda.empty_cache()
        det = Stage1Detector(f.parent / "weights/last.pt", imgsz)
        pp = load_or_run(folder, "parameters", det, params)
        objects, states = match_split(params, pp, ref_size=480, input_size=imgsz)
        # 固定 480 参考尺度用于跨分辨率比较同一批目标。另保存当前输入尺度的评价。
        options = [reference_stats(objects, states, c, cfg["target_band_480"]) for c in CONF_GRID]
        pick = max((r for r in options if r["fp_per_image"] <= cfg["fp_per_image_budget"]),
                   key=lambda r: (r["large_cls"]["recall"], -r["fp_per_image"]))
        row = dict(tag=tag, imgsz=imgsz, mode=m["recall"]["scale_mode"], threshold=threshold,
                   evaluation_threshold=tested_threshold, parameter=pick)
        save_json(folder / "parameter-curve.json", options)
        row["parameters_by_scale"] = band_evaluation(params, pp, imgsz, pick["conf"], tested_threshold)
        if official is not None:
            dp = load_or_run(folder, "development", det, development)
            d_objects, d_states = match_split(development, dp, ref_size=480, input_size=imgsz)
            row["development"] = reference_stats(d_objects, d_states, pick["conf"], cfg["target_band_480"])
            save_json(folder / "development-objects.json", d_objects)
            pred = load_or_run(folder, "official_val", det, official)
            objects, states = match_split(official, pred, ref_size=480, input_size=imgsz)
            scales = {im["id"]: effective_scales(im["width"], im["height"], imgsz) for im in official["images"]}
            for obj in objects:
                sx, sy = scales[obj["image_id"]]
                obj["input_short_side"] = min(obj["width"] * sx, obj["height"] * sy)
            row["official"] = reference_stats(objects, states, pick["conf"], cfg["target_band_480"])
            row["official_at_fixed_conf"] = reference_stats(objects, states, cfg["confidence"], cfg["target_band_480"])
            row["official_short_side"] = [recall_at(objects, pick["conf"], lo=a, hi=b,
                                                    key="input_short_side", mode="cls")
                                          for a, b in zip(EDGES, (*EDGES[1:], np.inf))]
            row["official_by_scale"] = band_evaluation(official, pred, imgsz, pick["conf"], tested_threshold)
            row["official_common_band"] = band_evaluation(official, pred, 480, pick["conf"], cfg["target_band_480"])[-2:]
            files = [image_path(official, i) for i in random.Random(cfg["seed"]).sample(official["images"], 20)]
            row["resources"], row["timing_samples"] = time_detector(det, files, conf=pick["conf"], max_det=500)
            from stage4_common import gflops, input_shape
            row["resources"].update(params=sum(p.numel() for p in det.model.parameters()),
                                    gflops=gflops(det, input_shape(det, 1360, 765)))
            save_json(folder / "objects.json", objects)
        del det
        save_json(folder / "summary.json", row)
        rows.append(row)
        save_json(aggregate, rows)
        print(tag, pick["large_cls"]["recall"], pick["fp_per_image"], flush=True)
    if stage == "screen":
        best = max((r for r in rows if r["mode"] != "uniform"),
                   key=lambda r: (r["parameter"]["large_cls"]["recall"], -r["parameter"]["fp_per_image"]))
        save_json(OUT / "screen-selection.json", {k: best[k] for k in ("tag", "mode", "threshold", "parameter")})


def environmental_eval(cfg, only=None):
    from stage4_robustness import boxes_for

    gt = load_split("official_val")
    frames = random.Random(cfg["seed"] + 1).sample(gt["images"], 60)
    ids = {im["id"] for im in frames}
    subset = dict(gt, images=frames)
    for key in ("annotations", "ignored_regions", "ignored_annotations", "other_annotations"):
        subset[key] = [a for a in gt[key] if a["image_id"] in ids]
    pixels = {im["id"]: imread(image_path(gt, im)) for im in frames}
    boxes = boxes_for(subset)
    settings = [r for r in read_json(OUT / "confirm-evaluation.json") if only is None or r["tag"] == only]
    result_path = OUT / "environment-results.json"
    result = read_json(result_path)["models"] if only and result_path.exists() else {}
    for condition in ("clean", *KINDS, "downsample"):
        arrays = {i: (arr if condition == "clean" else
                      degrade_image(arr) if condition == "downsample" else corrupt_eval(arr, condition, i, .8, boxes.get(i, ())))
                  for i, arr in pixels.items()}
        for job in settings:
            tag, imgsz, conf = job["tag"], job["imgsz"], job["parameter"]["conf"]
            det = Stage1Detector(OUT / "training/confirm" / tag / "weights/last.pt", imgsz)
            pred = {i: det.detect(arr, conf=.001, max_det=500) for i, arr in arrays.items()}
            save_preds(OUT / "environment" / tag / f"{condition}.pkl.gz", pred)
            objects, images = match_split(subset, pred, ref_size=480, input_size=imgsz)
            stats = reference_stats(objects, images, conf, cfg["target_band_480"])
            stats["input_bands"] = [recall_at(objects, conf, lo=lo, hi=hi, key="input_side", mode="cls")
                                     for lo, hi in zip(EDGES, (*EDGES[1:], np.inf))]
            result.setdefault(tag, {})[condition] = stats
            del det
        save_json(result_path, dict(images=sorted(ids), models=result))
        print(condition, flush=True)


def degrade_image(image):
    import cv2

    h, w = image.shape[:2]
    small = cv2.resize(image, (round(w * .6), round(h * .6)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("screen", "confirm", "environment"))
    parser.add_argument("--tag", help="只补跑一个实验臂")
    args = parser.parse_args()
    config = read_json(ROOT / "configs/scale_specialization.json")
    if args.stage == "environment":
        environmental_eval(config, args.tag)
    else:
        evaluation(args.stage, config, args.tag)
