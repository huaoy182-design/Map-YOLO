"""在预测落盘后评价 VisDrone 第三阶段对照，支持分方法续跑。"""

import argparse
import csv
import gzip
import hashlib
import json
import re
import statistics
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from importlib.metadata import version
from io import StringIO
from math import inf, isfinite
from pathlib import Path

import cv2
import numpy as np

from run_experiment import ROOT, save_json, sha256
from map_yolo.crop import union_area
from map_yolo.evaluation import _Labels, _partition_predictions, _rate
from map_yolo.scale_metrics import (
    COCO_IOUS, SIZE_BINS, _ap_stats, _bin_edges, _create_coco, _effective_area,
    _evaluate, _object_matches, _point_stats,
)
from map_yolo.visdrone import effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


MODEL_TO_VISDRONE = {number: number + 1 for number in range(10)}
FILES = re.compile(r"([A-Za-z][A-Za-z0-9]*)-(\d+)-(work|ap)\.jsonl\.gz")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def valid_box(box, width, height):
    left, top, right, bottom = box
    return 0 <= left < right <= width and 0 <= top < bottom <= height


def read_predictions(path, images, *, conf, max_det, budget):
    """按原图文件名对齐，检查分数和提交上限。零面积或倒序框单独计数。"""
    by_name = {Path(im["file_name"]).name: im for im in images}
    if len(by_name) != len(images):
        raise ValueError("对应评估的源图文件名必须唯一")
    predictions, traces = {}, {}
    degenerate = 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            image = by_name[row["image"]]
            image_id, w, h = image["id"], image["width"], image["height"]
            if image_id in predictions or (row["width"], row["height"]) != (w, h):
                raise ValueError(f"图像重复或尺寸不同：{path.name} / {row['image']}")
            boxes = row["crop_boxes"]
            if (len(boxes) > budget or any(not valid_box(box, w, h) for box in boxes)
                    or row["model_inputs"] != 1 + len(boxes) or row["candidate_count"] < len(boxes)):
                raise ValueError(f"候选数量、窗口边界或模型调用数错误：{path.name} / {row['image']}")
            if len(row["detections"]) > max_det:
                raise ValueError(f"检测提交超过每图上限：{path.name} / {row['image']}")
            detections = []
            for det in row["detections"]:
                left, top, right, bottom = det["xyxy"]
                score, category = det["confidence"], det["class_id"]
                if (not all(isfinite(value) for value in det["xyxy"])
                        or not conf < score <= 1 or type(category) is not int or category not in MODEL_TO_VISDRONE):
                    raise ValueError(f"检测框坐标、分数或类别无效：{path.name} / {row['image']}")
                if left >= right or top >= bottom:
                    degenerate += 1
                    continue
                if not valid_box(det["xyxy"], w, h):
                    raise ValueError(f"检测框越界：{path.name} / {row['image']}")
                detections.append(det)
            predictions[image_id] = detections
            traces[image_id] = dict(crop_boxes=boxes, model_inputs=row["model_inputs"],
                                    candidate_count=row["candidate_count"])
    if len(predictions) != len(by_name):
        raise ValueError(f"预测记录不完整：{path.name}，实得 {len(predictions)}，预期 {len(by_name)}")
    return predictions, traces, degenerate


def _covered(targets, windows, minimum):
    """每个真值要求单个窗口的交集达到覆盖阈值。"""
    if not windows:
        return np.zeros(len(targets), dtype=bool)
    targets, windows = np.asarray(targets, dtype=float).reshape(-1, 4), np.asarray(windows, dtype=float)
    lower = np.maximum(targets[:, None, :2], windows[None, :, :2])
    upper = np.minimum(targets[:, None, 2:], windows[None, :, 2:])
    overlap = np.maximum(upper - lower, 0).prod(axis=2)
    area = (targets[:, 2:] - targets[:, :2]).prod(axis=1)
    return (overlap >= minimum * area[:, None]).any(axis=1)


def candidate_summary(ground_truth, traces, tiny_ids, minimum):
    """统一用工作点提交的补检窗口统计覆盖和去重面积。"""
    annotations = defaultdict(list)
    for row in ground_truth["annotations"]:
        if not row["iscrowd"]:
            annotations[row["image_id"]].append(row)
    total = matched = tiny_total = tiny_matched = 0
    areas = []
    for image in ground_truth["images"]:
        image_id = image["id"]
        windows = traces[image_id]["crop_boxes"]
        rows = annotations[image_id]
        targets = [(x, y, x + w, y + h) for x, y, w, h in (ann["bbox"] for ann in rows)]
        found = _covered(targets, windows, minimum)
        tiny = np.asarray([ann["id"] in tiny_ids for ann in rows], dtype=bool)
        total += len(targets)
        matched += int(found.sum())
        tiny_total += int(tiny.sum())
        tiny_matched += int(found[tiny].sum())
        areas.append(union_area(windows) / (image["width"] * image["height"]))
    return dict(
        count=total, covered=matched, recall=_rate(matched, total), tiny_count=tiny_total,
        tiny_covered=tiny_matched, tiny_recall=_rate(tiny_matched, tiny_total),
        mean_crop_area_ratio=statistics.mean(areas),
        mean_windows=statistics.mean(len(row["crop_boxes"]) for row in traces.values()),
        mean_candidates=statistics.mean(row["candidate_count"] for row in traces.values()),
        mean_model_inputs=statistics.mean(row["model_inputs"] for row in traces.values()),
    )


def _fast_ap(coco, grouped, scales, ranges, max_det):
    """加速版只用于 AP 汇总，工作点身份始终来自标准 COCOeval。"""
    from faster_coco_eval import COCO, COCOeval_faster

    labels = COCO()
    labels.dataset = coco.dataset
    labels.createIndex()
    rows = []
    for (image, category), boxes in grouped.items():
        for score, (left, top, right, bottom) in boxes:
            box = [left, top, right - left, bottom - top]
            rows.append(dict(image_id=image, category_id=category, bbox=box, score=score))
    if rows:
        predictions = labels.loadRes(rows)
        for row in predictions.anns.values():
            row["area"] = _effective_area(row["bbox"], scales[row["image_id"]])
    else:
        predictions = COCO()
        predictions.dataset = dict(images=labels.dataset["images"], categories=labels.dataset["categories"],
                                   annotations=[])
        predictions.createIndex()
    evaluator = COCOeval_faster(labels, predictions, "bbox", print_function=lambda *_: None)
    evaluator.params.iouThrs = np.asarray(COCO_IOUS)
    evaluator.params.areaRng = ranges
    evaluator.params.areaRngLbl = ["all", *(str(i) for i in range(len(ranges) - 1))]
    evaluator.params.maxDets = [max_det]
    evaluator.evaluate()
    evaluator.accumulate()
    return evaluator


def score_predictions(ground_truth, operating, ap, cfg, backend):
    """共享全图 640 标尺，给极小目标 [0,T) 附加独立的 COCO 面积区间。"""
    labels = _Labels(ground_truth)
    scales = {identity: effective_scales(width, height, cfg["imgsz"])
              for identity, (width, height) in labels.sizes.items()}
    at_work, _ = _partition_predictions(labels, operating, None)
    at_ap, _ = _partition_predictions(labels, ap, None)
    tiny_edge = float(np.nextafter(cfg["tiny_px"] ** 2, -inf))
    ranges = [[0, inf], *_bin_edges(SIZE_BINS), [0, tiny_edge]]
    work_iou, max_det = cfg["match_iou"], cfg["max_det"]
    with redirect_stdout(StringIO()):
        truth = _create_coco(labels, scales)
        working = _evaluate(truth, at_work, scales, ranges, [work_iou], max_det, ap=False)
        if backend == "faster-coco-eval":
            lower = _fast_ap(truth, at_ap, scales, ranges, max_det)
        else:
            lower = _evaluate(truth, at_ap, scales, ranges, COCO_IOUS, max_det, ap=True)
    global_matches = _object_matches(working, ranges[0], work_iou)
    ids, tiny_ids, matches = [], set(), set()
    for positive_id, ann in enumerate(ground_truth["annotations"], 1):
        if ann["iscrowd"]:
            continue
        identity = ann["id"]
        ids.append((ann["image_id"], identity))
        if truth.anns[positive_id]["area"] <= tiny_edge:
            tiny_ids.add(identity)
        if positive_id in global_matches:
            matches.add(identity)

    def metrics(area_index):
        return dict(**_point_stats(working, ranges[area_index]), **_ap_stats(lower, area_index))

    bins = [dict(lower_px=left, upper_px=right, **metrics(index))
            for index, (left, right) in enumerate(zip(SIZE_BINS, (*SIZE_BINS[1:], None)), 1)]
    overall, tiny = metrics(0), metrics(len(ranges) - 1)
    if len(matches) != overall["true_positives"] or len(tiny_ids) != tiny["ground_truth_count"]:
        raise ValueError("匹配编号、全尺寸 TP 或极小目标计数不一致")
    ids_hash = hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode("utf-8")).hexdigest()
    return dict(overall=overall, tiny=tiny, bins=bins, matched_ids=sorted(matches),
                tiny_matched_ids=sorted(matches & tiny_ids), eligible_ids_sha256=ids_hash), tiny_ids


def pair_files(directory, take=None):
    """只发现已原子发布的工作点和低阈值成对文件，忽略仍写入的 .partial。"""
    seen = defaultdict(dict)
    for path in directory.glob("*.jsonl.gz"):
        match = FILES.fullmatch(path.name)
        if match:
            method, budget, phase = match.groups()
            seen[method, int(budget)][phase] = path
    completed = {key: (pair["work"], pair["ap"]) for key, pair in seen.items() if set(pair) == {"work", "ap"}}
    if take is not None:
        missing = set(take) - completed.keys()
        if missing:
            raise ValueError(f"这些方法的工作点与 AP 预测尚未齐全：{sorted(missing)}")
        completed = {key: completed[key] for key in take}
    if ("A", 0) not in completed:
        raise ValueError("恢复比较需要同一运行中完整的 A-0 两份预测")
    return completed


def publish_json(path, value):
    """结果只在 JSON 完整写入后出现在其正式路径。"""
    part = path.with_suffix(".json.partial")
    save_json(part, value)
    part.replace(path)


def evaluate_one(inputs):
    """每个进程单独加载当前标注与一个方法。只复用指纹完全一致的缓存。"""
    paths, annotation_path, output, cfg, fingerprint, method, budget, backend = inputs
    if sha256(annotation_path) != fingerprint["label_sha256"]:
        raise ValueError("标注在评价前被修改")
    digest = dict(fingerprint, work_sha256=sha256(paths[0]), ap_sha256=sha256(paths[1]))
    if output.exists():
        saved = read_json(output)
        if saved["fingerprint"] == digest:
            return saved
    cv2.setNumThreads(1)
    annotations = read_json(annotation_path)
    images = annotations["images"]
    work, traces, invalid_work = read_predictions(
        paths[0], images, conf=cfg["operating_conf"], max_det=cfg["max_det"], budget=budget,
    )
    ap, _, invalid_ap = read_predictions(
        paths[1], images, conf=cfg["ap_conf"], max_det=cfg["max_det"], budget=budget,
    )
    truth, predictions, audit = prepare_visdrone_evaluation(
        annotations, {"work": work, "ap": ap}, category_id_map=MODEL_TO_VISDRONE,
    )
    metrics, tiny_ids = score_predictions(truth, predictions["work"], predictions["ap"], cfg, backend)
    proposals = candidate_summary(truth, traces, tiny_ids, cfg["coverage"])
    result = dict(method=method, budget=budget, image_count=len(images), fingerprint=digest,
                  audit=audit, invalid_work=invalid_work, invalid_ap=invalid_ap,
                  candidates=proposals, **metrics)
    publish_json(output, result)
    print(f"评估完成 {method}-{budget}，{len(images)} 张", flush=True)
    return result


def recovery(result, baseline):
    if result["eligible_ids_sha256"] != baseline["eligible_ids_sha256"]:
        raise ValueError("方法与基线的可评估标注身份不同")
    report = {}
    for scope, field in (("overall", "matched_ids"), ("tiny", "tiny_matched_ids")):
        before, after = set(baseline[field]), set(result[field])
        count = baseline[scope]["ground_truth_count"]
        missed = count - len(before)
        report[scope] = dict(recovered=len(after - before), lost=len(before - after), baseline_missed=missed,
                             recovered_fraction=_rate(len(after - before), missed),
                             false_positive_delta=result[scope]["false_positives"] - baseline[scope]["false_positives"])
    return report


def export_report(run, split, results, fingerprint):
    baseline = next(result for result in results if (result["method"], result["budget"]) == ("A", 0))
    reports, rows = [], []
    for result in sorted(results, key=lambda row: (row["method"], row["budget"])):
        pairs = recovery(result, baseline)
        report = {k: v for k, v in result.items() if k not in ("matched_ids", "tiny_matched_ids")}
        reports.append(dict(report, recovery=pairs))
        row = {k: result[k] for k in ("method", "budget", "image_count", "invalid_work", "invalid_ap")}
        for section in ("overall", "tiny"):
            row.update({f"{section}_{key}": value for key, value in (result[section] | pairs[section]).items()})
        row.update({f"candidate_{key}": value for key, value in result["candidates"].items()})
        rows.append(row)
    publish_json(run / f"evaluation-{split}.json", dict(
        split=split, annotation_fingerprint=fingerprint, evaluated_pairs=len(rows), rows=reports,
    ))
    target = run / f"evaluation-{split}.csv"
    part = target.with_suffix(".csv.partial")
    with part.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    part.replace(target)


def launch(run, split, take=None, jobs=1, backend="pycocotools"):
    """使用同一配置、同一标注、同一冻结权重，逐对评价后更新表格。"""
    cfg_path = run / "config.json"
    cfg, manifest = read_json(cfg_path), read_json(run / "manifest.json")
    dataset_path = ROOT / cfg["dataset"]
    if sha256(cfg_path) != manifest["config_sha256"] or sha256(dataset_path) != manifest["data_sha256"]:
        raise ValueError("冻结配置或数据拆分已改变")
    dataset = read_json(dataset_path)
    annotation_path = dataset_path.parent / f"{split}.json"
    truth = read_json(annotation_path)
    if sorted(Path(im["file_name"]).name for im in truth["images"]) != sorted(dataset["splits"][split]["files"]):
        raise ValueError("离线标注清单与预测拆分名单不一致")
    completed = pair_files(run / split, take)
    # 记录评价代码与后端版本，避免在算法变化后复用旧指标。
    fingerprints = dict(config_sha256=sha256(cfg_path), label_sha256=sha256(annotation_path),
                        split_sha256=manifest["data_sha256"], weight_sha256=manifest["weight_sha256"],
                        backend=backend, backend_version=version(backend),
                        work_evaluator_version=version("pycocotools"),
                        evaluation_code_sha256=sha256(Path(__file__)),
                        measure_code_sha256={name: sha256(ROOT / "src/map_yolo" / f"{name}.py")
                                             for name in ("scale_metrics", "evaluation", "visdrone_metrics", "visdrone")})
    outputs = run / "evaluation" / split
    outputs.mkdir(parents=True, exist_ok=True)
    queue = [(paths, annotation_path, outputs / f"{method}-{budget}.json", cfg, fingerprints,
              method, budget, backend) for (method, budget), paths in completed.items()]
    if jobs == 1:
        results = [evaluate_one(task) for task in queue]
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            futures = [executor.submit(evaluate_one, task) for task in queue]
            results = [future.result() for future in as_completed(futures)]
    export_report(run, split, results, fingerprints)
    return results


def _selector(value):
    method, budget = value.split("-", 1)
    return method, int(budget)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="official_val")
    parser.add_argument("--take", type=_selector, nargs="+", help="例如 A-0 B-0 G-12，只评价已经落盘的组合")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--ap-backend", choices=("pycocotools", "faster-coco-eval"), default="pycocotools")
    args = parser.parse_args()
    if args.jobs <= 0:
        parser.error("--jobs 须为正整数")
    launch(args.run, args.split, args.take, args.jobs, args.ap_backend)
