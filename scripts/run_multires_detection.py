"""固定已训练权重，比较原图区、低分辨率、中分辨率和异常池化搜索。"""

import argparse
import gzip
import json
import random
import statistics
import time
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

from evaluate_stage3_benchmark import _fast_ap
from stage4_common import ROOT, image_path, imread, read_json, save_json, sha256
from study_multires import OUT, coverage, get_split, propose, records, tiny_set

from map_yolo.crop import union_area
from map_yolo.dual_branch import fuse_preserving
from map_yolo.evaluation import _Labels, _partition_predictions
from map_yolo.scale_metrics import _ap_stats, _create_coco, _evaluate, _object_matches, _point_stats
from map_yolo.stage1_interface import draw_mask
from map_yolo.stage3_detector import Predictor, predict_windows
from map_yolo.visdrone import effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


def base_predict(image, predictor, cfg):
    predictor.batches.clear()
    result, = predictor.predict([image])
    # 给所有追加分支共用一个固定的低置信度框配额，保留工作点的全图前缀。
    return result[:cfg["base_cap"]]


def soft_mask(image, base, cfg):
    h, w = image.shape[:2]
    sx, sy = effective_scales(w, h, cfg["low_size"])
    boxes = [b["xyxy"] for b in base if b["confidence"] >= cfg["reliable_conf"] and
             (b["xyxy"][2] - b["xyxy"][0]) * (b["xyxy"][3] - b["xyxy"][1]) * sx * sy >= cfg["mask_min_side"] ** 2]
    return draw_mask(image.shape, boxes, "shrink", cfg["mask_shrink"])


def crop_branch(image, predictor, job, cfg, *, budget, mask):
    response, windows, candidates, timing = propose(image, job, cfg, mask)
    shape = response.shape
    del response
    windows = windows[:budget]
    t0 = time.perf_counter()
    local = list(predict_windows(image, windows, predictor, cfg["batch"]))
    timing["crop_detection_ms"] = (time.perf_counter() - t0) * 1000
    return dict(windows=windows, local=local, scores_shape=shape, candidate_count=candidates, timing=timing)


def merge(base, local, cfg):
    return fuse_preserving(base, (row for crop in local for row in crop), iou_threshold=cfg["fuse_iou"],
                           max_det=cfg["max_det"])


def quality(split, gt, branches, cfg, detector):
    paths = {name: OUT / f"raw-{split}-{name}.jsonl.gz" for name in ("base", *branches)}
    pending = {name for name, p in paths.items() if not p.exists()}
    if not pending:
        return paths
    budget = max(cfg["crop_budgets"])
    with ExitStack() as stack:
        streams = {name: stack.enter_context(gzip.open(str(paths[name]) + ".tmp", "wt", encoding="utf-8"))
                   for name in pending}
        for j, frame in enumerate(gt["images"], 1):
            image = imread(image_path(gt, frame))
            base = base_predict(image, detector, cfg)
            if "base" in streams:
                streams["base"].write(json.dumps(dict(image_id=frame["id"], predictions=base)) + "\n")
            mask = soft_mask(image, base, cfg)
            for name, job in branches.items():
                if name in streams:
                    result = crop_branch(image, detector, job, cfg, budget=budget, mask=mask)
                    streams[name].write(json.dumps(dict(image_id=frame["id"], **result)) + "\n")
            if j % 25 == 0:
                print(f"quality {split} {j}/{len(gt['images'])}", flush=True)
    for name in pending:
        Path(str(paths[name]) + ".tmp").replace(paths[name])
    return paths


def read_records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def evaluate(gt, preds, cfg):
    at_work = {i: [d for d in rows if d["confidence"] >= cfg["match_conf"]] for i, rows in preds.items()}
    gt, mapped, _ = prepare_visdrone_evaluation(gt, {"work": at_work, "ap": preds},
                                               category_id_map={k: k + 1 for k in range(10)})
    labels = _Labels(gt)
    scales = {i: effective_scales(w, h, cfg["low_size"]) for i, (w, h) in labels.sizes.items()}
    work, _ = _partition_predictions(labels, mapped["work"], None)
    low, _ = _partition_predictions(labels, mapped["ap"], None)
    bands = [[0, np.inf], [0, np.nextafter(cfg["tiny_px"] ** 2, -np.inf)], [24 ** 2, np.inf]]
    with redirect_stdout(StringIO()):
        truth = _create_coco(labels, scales)
        point = _evaluate(truth, work, scales, bands, [cfg["match_iou"]], cfg["max_det"], ap=False)
        ap = _fast_ap(truth, low, scales, bands, cfg["max_det"])
    rows = {n: {**_point_stats(point, bands[j]), **_ap_stats(ap, j)} for j, n in enumerate(("all", "tiny", "regular"))}
    matched = _object_matches(point, bands[0], cfg["match_iou"])
    rows["tiny_ids"] = sorted(gt["annotations"][i - 1]["id"] for i in matched
                              if truth.anns[i]["area"] <= bands[1][1])
    return rows


def quality_summary(gt, paths, cfg):
    base = {r["image_id"]: r["predictions"] for r in read_records(paths["base"])}
    images = {a["id"]: a for a in gt["images"]}
    all_gt = records(gt)
    tiny = {i: tiny_set(all_gt[i], im, cfg) for i, im in images.items()}
    count = sum(map(len, tiny.values()))
    summary = {"base-0": evaluate(gt, base, cfg)}
    baseline = set(summary["base-0"]["tiny_ids"])
    missed = {i: [a for a in anns if a["id"] not in baseline] for i, anns in tiny.items()}
    for name, path in paths.items():
        if name == "base":
            continue
        # 一次只留一个架构的原始候选和一个预算的融合输出，限制内存占用。
        raw = list(read_records(path))
        for b in cfg["crop_budgets"]:
            predictions, total_area, total_crops, total_covered, missed_covered = {}, [], [], 0, 0
            for r in raw:
                i = r["image_id"]
                windows = r["windows"][:b]
                predictions[i] = merge(base[i], r["local"][:b], cfg)
                total_crops.append(len(windows))
                im = images[i]
                total_area.append(union_area(windows) / (im["width"] * im["height"]))
                total_covered += int(coverage(tiny[i], windows, cfg["coverage_fraction"]).sum())
                missed_covered += int(coverage(missed[i], windows, cfg["coverage_fraction"]).sum())
            row = evaluate(gt, predictions, cfg)
            matched = set(row["tiny_ids"])
            row.update(coverage=total_covered / count, missed_coverage=missed_covered / (count - len(baseline)),
                       covered_targets=total_covered, missed_covered=missed_covered,
                       total_tiny=count, original_tiny_missed=count - len(baseline),
                       recovered=len(matched - baseline), lost=len(baseline - matched),
                       mean_area=float(np.mean(total_area)), mean_windows=float(np.mean(total_crops)),
                       mean_candidates=float(np.mean([r["candidate_count"] for r in raw])),
                       actual_budget_images=sum(n == b for n in total_crops))
            summary[f"{name}-{b}"] = row
            print("evaluate", name, b, row["tiny"]["ap50_95"], row["recovered"], flush=True)
        del raw
    return summary


def timing(gt, branches, cfg, detector):
    """每个预算独立执行真实 GPU 请求，读图前后同步 CUDA，不从缓存时间外推。"""
    proc = psutil.Process()
    images = random.Random(cfg["seed"]).sample(gt["images"], cfg["timing_images"])
    plan = [("base", 0)] + [(name, b) for name in branches for b in cfg["crop_budgets"]]
    rows = {f"{name}-{b}": [] for name, b in plan}
    dev = torch.device("cuda:0")

    def request(name, b, im):
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        t0 = time.perf_counter()
        image = imread(image_path(gt, im))
        t1 = time.perf_counter()
        base = base_predict(image, detector, cfg)
        t2 = time.perf_counter()
        parts = dict(decode_ms=(t1-t0)*1000, full_detection_ms=(t2-t1)*1000)
        if name != "base":
            mask = soft_mask(image, base, cfg)
            masked = time.perf_counter()
            result = crop_branch(image, detector, branches[name], cfg, budget=b, mask=mask)
            start = time.perf_counter()
            merge(base, result["local"], cfg)
            parts.update(mask_ms=(masked-t2)*1000, **result["timing"], fusion_ms=(time.perf_counter()-start)*1000)
        torch.cuda.synchronize(dev)
        return dict(image_id=im["id"], e2e_ms=(time.perf_counter()-t0)*1000, **parts,
                    resident_mib=proc.memory_info().rss/2**20, allocated_mib=torch.cuda.max_memory_allocated(dev)/2**20,
                    reserved_mib=torch.cuda.max_memory_reserved(dev)/2**20)

    for name, b in plan:
        request(name, b, images[0])
    for rep in range(cfg["timing_repeats"]):
        for name, b in plan if rep % 2 == 0 else reversed(plan):
            rows[f"{name}-{b}"].extend(dict(request(name, b, im), repeat=rep)
                                       for im in (images if rep % 2 == 0 else reversed(images)))
    return {k: dict(rows=v, median_e2e_ms=statistics.median(r["e2e_ms"] for r in v),
                    p90_e2e_ms=float(np.percentile([r["e2e_ms"] for r in v], 90)),
                    peak_observed_rss_mib=max(r["resident_mib"] for r in v),
                    peak_allocated_mib=max(r["allocated_mib"] for r in v),
                    stage_mean_ms={key: statistics.fmean(r[key] for r in v) for key in v[0]
                                   if key.endswith("_ms")}) for k, v in rows.items()}


def time_choices(summary, speed):
    choices = {}
    for budget in (30, 50, 80, 120, 160):
        ok = [k for k in summary if speed[k]["median_e2e_ms"] <= budget]
        choices[budget] = max(ok, key=lambda k: (summary[k]["tiny"]["ap50_95"],
                                                 -speed[k]["median_e2e_ms"])) if ok else None
    return choices


def main(split, cfg):
    branches = read_json(OUT / "frozen-branches.json")
    gt = get_split(split, cfg)
    weights = ROOT / cfg["weights"]
    detector = Predictor(weights, "cuda:0", cfg["low_size"], cfg["ap_conf"], .7, cfg["max_det"])
    paths = quality(split, gt, branches, cfg, detector)
    tq = OUT / f"speed-{split}.json"
    if not tq.exists():
        save_json(tq, timing(gt, branches, cfg, detector))
    summary = quality_summary(gt, paths, cfg)
    save_json(OUT / f"detection-{split}.json", dict(weights_sha256=sha256(weights), images=len(gt["images"]),
                                                    methods=summary))
    if split == "parameters":
        speeds = read_json(tq)
        save_json(OUT / "frozen-time-choices.json", time_choices(summary, speeds))
        save_json(OUT / "frozen-time-by-branch.json",
                  {name: time_choices({k: s for k, s in summary.items() if k.startswith(name + "-")}, speeds)
                   for name in ("base", *branches)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("parameters", "official_val"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    main(args.split, read_json(ROOT / "configs/multi_resolution.json"))
