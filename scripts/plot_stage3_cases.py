"""用完整验证结果复现实际补检成功和两种仍漏检的案例。"""

import argparse
import statistics
from collections import defaultdict
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

from evaluate_stage3_benchmark import MODEL_TO_VISDRONE, read_json, read_predictions
from run_experiment import ROOT, save_json, sha256
from map_yolo.evaluation import _area, _intersection, _iou
from map_yolo.visdrone import CLASS_NAMES, effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


GT_COLOR = "#f040ab"
PRED_COLOR = "#1acde6"
WINDOW_COLOR = "#f4bc25"
CASE_TITLES = {
    "recovered": "Recovered",
    "covered_miss": "Covered, still missed",
    "uncovered_miss": "Uncovered, still missed",
}


def best_overlap(predictions, target, category=None):
    """取最高 IoU，仅作为局部视觉证据。正式匹配仍以评估记录中的 ID 为准。"""
    candidates = ((_iou(p["xyxy"], target), p["confidence"], p) for p in predictions
                  if category is None or p["class_id"] == category)
    winner = max(candidates, key=lambda p: p[:2], default=None)
    return dict(winner[2], iou=winner[0]) if winner and winner[0] > 0 else None


def choose_cases(ground_truth, predictions, traces, a_matched, g_matched, cfg):
    images = {row["id"]: row for row in ground_truth["images"]}
    groups = defaultdict(list)
    iou = cfg["match_iou"]
    for annotation in ground_truth["annotations"]:
        if annotation["iscrowd"]:
            continue
        target_id, image_id, category = (annotation[k] for k in ("id", "image_id", "category_id"))
        image = images[image_id]
        x, y, w, h = annotation["bbox"]
        sx, sy = effective_scales(image["width"], image["height"], cfg["imgsz"])
        effective = sqrt(w * sx * h * sy)
        if effective >= cfg["tiny_px"] or target_id in a_matched:
            continue
        target = (x, y, x + w, y + h)
        box = max(traces[image_id]["crop_boxes"], key=lambda b: _intersection(target, b), default=None)
        fraction = _intersection(target, box) / _area(target) if box else 0
        covered = fraction >= cfg["coverage"]
        full = predictions["A"][image_id]
        dual = predictions["G"][image_id]
        same_a = best_overlap(full, target, category)
        same_g = best_overlap(dual, target, category)
        # 跳过仅因拥挤框争用导致的案例，让图中的证据与一对一匹配结论一致。
        if same_a and same_a["iou"] >= iou:
            continue
        local_a = best_overlap(full, target)
        if target_id in g_matched and same_g and same_g["iou"] >= iou:
            outcome = "recovered"
            local_g = same_g
        elif target_id not in g_matched and (same_g is None or same_g["iou"] < iou):
            outcome = "covered_miss" if covered else "uncovered_miss"
            local_g = best_overlap(dual, target)
        else:
            continue
        groups[outcome].append(dict(
            annotation_id=target_id, image_id=image_id, image=image["file_name"],
            category_id=category, effective_side_px=effective, gt_xyxy=target,
            window_xyxy=box if fraction > 0 else None, window_coverage=fraction,
            a_evidence=local_a, g_evidence=local_g,
        ))
    selected = {}
    for outcome, pool in groups.items():
        vehicles = [row for row in pool if row["category_id"] >= 3]
        if vehicles:
            pool = vehicles
        if outcome == "covered_miss":
            confused = [row for row in pool if row["g_evidence"] and row["g_evidence"]["iou"] >= iou]
            if confused:
                pool = confused
        median = statistics.median(item["effective_side_px"] for item in pool)
        selected[outcome] = min(pool, key=lambda item: (
            abs(item["effective_side_px"] - median), item["annotation_id"]
        ))
    return selected


def box_patch(axis, box, color, offset=(0, 0)):
    x1, y1, x2, y2 = box
    axis.add_patch(Rectangle((x1 - offset[0], y1 - offset[1]), x2 - x1, y2 - y1,
                             fill=False, ec=color, linewidth=1.45))


def prediction_title(label, evidence):
    if not evidence:
        return f"{label} · no overlapping box"
    category = CLASS_NAMES[evidence["class_id"] - 1]
    return f"{label} · {category} {evidence['confidence']:.2f}, IoU {evidence['iou']:.2f}"


def draw(cases, image_root, destination, split, budget):
    order = [key for key in CASE_TITLES if key in cases]
    if not order:
        return False
    figure, axes = plt.subplots(len(order), 3, figsize=(12.8, 3.4 * len(order) + 0.8),
                               squeeze=False, layout="constrained")
    for row_index, outcome in enumerate(order):
        case = cases[outcome]
        with Image.open(image_root / case["image"]) as image_file:
            image = image_file.convert("RGB")
        target = case["gt_xyxy"]
        margin = max(18, 1.2 * max(target[2] - target[0], target[3] - target[1]))
        left, upper = max(0, int(target[0] - margin)), max(0, int(target[1] - margin))
        right, lower = min(image.width, int(target[2] + margin)), min(image.height, int(target[3] + margin))
        zoom = image.crop((left, upper, right, lower))
        overview, before, after = axes[row_index]
        overview.imshow(image)
        box_patch(overview, target, GT_COLOR)
        if case["window_xyxy"]:
            box_patch(overview, case["window_xyxy"], WINDOW_COLOR)
        overview.set_title(f"{CASE_TITLES[outcome]} · "
                           f"{CLASS_NAMES[case['category_id'] - 1]} · {case['effective_side_px']:.1f} px\n"
                           f"Best window covers {case['window_coverage']:.0%} of target", loc="left")
        for pane, label, evidence in ((before, "A", case["a_evidence"]), (after, "G", case["g_evidence"])):
            pane.imshow(zoom)
            box_patch(pane, target, GT_COLOR, (left, upper))
            if evidence:
                box_patch(pane, evidence["xyxy"], PRED_COLOR, (left, upper))
            pane.set_xlim(0, zoom.width)
            pane.set_ylim(zoom.height, 0)
            pane.set_title(prediction_title(label, evidence), loc="left")
        for pane in axes[row_index]:
            pane.axis("off")
    figure.suptitle(f"VisDrone {split} · baseline and scale-aware branch at budget {budget}\n"
                    "Insets display the same original pixels. Case outcomes use working-point evaluation.")
    figure.legend(
        handles=[Line2D([0], [0], color=color, label=label) for color, label in
                 ((GT_COLOR, "Ground truth"), (PRED_COLOR, "Displayed prediction"),
                  (WINDOW_COLOR, "Best overlapping crop window"))],
        loc="outside lower center", ncols=3, frameon=False,
    )
    figure.savefig(destination, dpi=175)
    plt.close(figure)
    return True


def launch(run, split, budget):
    cfg = read_json(run / "config.json")
    dataset_path = ROOT / cfg["dataset"]
    split_manifest = read_json(dataset_path)["splits"][split]
    annotation_path = dataset_path.parent / f"{split}.json"
    labels = read_json(annotation_path)
    data = read_json(dataset_path)
    image_root = Path(data["sources"][split_manifest["source"]]["image_root"])
    results, raw, traces = {}, {}, {}
    for method, limit in (("A", 0), ("G", budget)):
        results[method] = read_json(run / "evaluation" / split / f"{method}-{limit}.json")
        path = run / split / f"{method}-{limit}-work.jsonl.gz"
        if results[method]["fingerprint"]["work_sha256"] != sha256(path):
            raise ValueError("绘图输入不是已评价的工作点预测")
        if results[method]["fingerprint"]["label_sha256"] != sha256(annotation_path):
            raise ValueError("绘图标注与评价标注不同")
        raw[method], traces[method], _ = read_predictions(
            path, labels["images"], conf=cfg["operating_conf"], max_det=cfg["max_det"], budget=limit
        )
    if results["A"]["eligible_ids_sha256"] != results["G"]["eligible_ids_sha256"]:
        raise ValueError("两个方法拥有不同的有效真值编号")
    truth, filtered, _ = prepare_visdrone_evaluation(labels, raw, category_id_map=MODEL_TO_VISDRONE)
    cases = choose_cases(truth, filtered, traces["G"],
                         set(results["A"]["tiny_matched_ids"]), set(results["G"]["tiny_matched_ids"]), cfg)
    folder = run / "plots" / split
    folder.mkdir(parents=True, exist_ok=True)
    if draw(cases, image_root, folder / f"working_point_cases_budget{budget}.png", split, budget):
        for case in cases.values():
            case["image_sha256"] = sha256(image_root / case["image"])
    save_json(folder / f"working_point_cases_budget{budget}.json", dict(split=split, budget=budget, cases=cases))
    print(f"实测案例 {', '.join(cases)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", choices=("parameters", "official_val"), default="official_val")
    parser.add_argument("--budget", type=int, default=8)
    args = parser.parse_args()
    launch(args.run, args.split, args.budget)
