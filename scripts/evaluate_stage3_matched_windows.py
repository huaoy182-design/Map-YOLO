"""用同一批实际窗口数量和尺寸一致的图像复核固定窗口对照。"""

import argparse
import csv
import gzip
import json
from pathlib import Path

import cv2

from evaluate_stage3_benchmark import (
    MODEL_TO_VISDRONE, ROOT, candidate_summary, pair_files, prepare_visdrone_evaluation,
    publish_json, read_json, read_predictions, recovery, score_predictions, sha256,
)


FIXED_METHODS = ("C", "D7", "D19", "D42", "E", "F", "G")


def eligible_names(path, budget, side):
    """判断实际生成的原图窗口，不用配置上限代替数量。"""
    eligible = set()
    seen = set()
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            name = row["image"]
            if name in seen:
                raise ValueError(f"重复图像：{path.name} / {name}")
            seen.add(name)
            boxes = row["crop_boxes"]
            if (len(boxes) == len({tuple(box) for box in boxes}) == budget and row["model_inputs"] == budget + 1
                    and all(right - left == bottom - top == side for left, top, right, bottom in boxes)):
                eligible.add(name)
    return eligible, seen


def launch(run, split, budget, backend):
    cfg_path = run / "config.json"
    cfg = read_json(cfg_path)
    manifest = read_json(run / "manifest.json")
    data = ROOT / cfg["dataset"]
    if (sha256(cfg_path), sha256(data)) != (manifest["config_sha256"], manifest["data_sha256"]):
        raise ValueError("冻结配置或数据拆分已改变")
    if budget not in cfg["budgets"]:
        raise ValueError("所选数量未参与冻结实验")
    annotation_path = data.parent / f"{split}.json"
    labels = read_json(annotation_path)
    expected = {Path(row["file_name"]).name for row in labels["images"]}
    choices = [("A", 0), *((method, budget) for method in FIXED_METHODS)]
    pairs = pair_files(run / split, choices)
    accepted = set(expected)
    eligible_counts = {}
    for method in FIXED_METHODS:
        eligible = set(expected)
        for path in pairs[method, budget]:
            valid, all_names = eligible_names(path, budget, cfg["crop_side"])
            if all_names != expected:
                raise ValueError(f"提交图像名单与标注不同：{path.name}")
            eligible &= valid
        eligible_counts[method] = len(eligible)
        accepted &= eligible
    report = dict(split=split, crop_side=cfg["crop_side"], budget=budget, imgsz=cfg["imgsz"],
                  source_image_count=len(expected), image_count=len(accepted), images=sorted(accepted),
                  eligible_by_method=eligible_counts, backend=backend,
                  config_sha256=sha256(cfg_path), labels_sha256=sha256(annotation_path),
                  weights_sha256=manifest["weight_sha256"])
    if not accepted or accepted == expected:
        # 全部图像满足条件时，主表即严格对照。不生成重复评价结果。
        report["use_full_split_table"] = accepted == expected
        report["rows"] = []
        return report

    cv2.setNumThreads(1)
    ids = {row["id"] for row in labels["images"] if Path(row["file_name"]).name in accepted}
    subset = {
        **labels,
        "images": [row for row in labels["images"] if row["id"] in ids],
        **{
            key: [row for row in labels[key] if row["image_id"] in ids]
            for key in ("annotations", "ignored_regions", "ignored_annotations", "other_annotations")
        },
    }
    baseline, reports = None, []
    for (method, cap), (work_path, ap_path) in pairs.items():
        common = dict(images=labels["images"], max_det=cfg["max_det"], budget=cap)
        work, trace, _ = read_predictions(work_path, conf=cfg["operating_conf"], **common)
        ap, _, _ = read_predictions(ap_path, conf=cfg["ap_conf"], **common)
        source = {"work": {i: work[i] for i in ids}, "ap": {i: ap[i] for i in ids}}
        truth, predictions, _ = prepare_visdrone_evaluation(subset, source, category_id_map=MODEL_TO_VISDRONE)
        metrics, tiny_ids = score_predictions(truth, predictions["work"], predictions["ap"], cfg, backend)
        if method == "A":
            baseline = metrics
        proposal = candidate_summary(truth, {i: trace[i] for i in ids}, tiny_ids, cfg["coverage"])
        restored = recovery(metrics, baseline)
        row = dict(method=method, budget=cap)
        for scope in ("overall", "tiny"):
            row.update({f"{scope}_{key}": value for key, value in (metrics[scope] | restored[scope]).items()})
        row.update({f"candidate_{key}": value for key, value in proposal.items()})
        reports.append(row)
        print(f"固定窗口复核 {method}-{cap}，{len(accepted)} 张", flush=True)
    return dict(report, use_full_split_table=False, rows=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="official_val")
    parser.add_argument("--budget", type=int, default=8)
    parser.add_argument("--ap-backend", choices=("pycocotools", "faster-coco-eval"), default="pycocotools")
    args = parser.parse_args()
    result = launch(args.run, args.split, args.budget, args.ap_backend)
    target = args.run / f"matched-windows-{args.split}-{args.budget}"
    publish_json(target.with_suffix(".json"), result)
    if result["rows"]:
        part = target.with_suffix(".csv.partial")
        with part.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(result["rows"][0]))
            writer.writeheader()
            writer.writerows(result["rows"])
        part.replace(target.with_suffix(".csv"))
    print(f"固定窗口共同切片图像 {result['image_count']}/{result['source_image_count']}")
