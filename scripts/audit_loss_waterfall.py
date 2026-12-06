"""Audit the four-stage tiny-object loss waterfall, ghost-box suppression, and truncation FPs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from map_yolo.dual_branch import fuse_preserving
from map_yolo.evaluation import _Labels, _partition_predictions
from map_yolo.scale_metrics import _create_coco, _evaluate, _object_matches
from map_yolo.visdrone import effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation
from run_multires_detection import read_records
from stage4_common import ROOT, read_json, save_json
from study_multires import OUT as MULTIRES_OUT, coverage, get_split, records, tiny_set


DEFAULT_OUT = ROOT / "runs/step1_ctcf/waterfall"
CTCF_DETECTION_PATH = ROOT / "runs/step1_ctcf/detection-official_val-ctcf.json"


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_intersection(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h


def box_iou(a, b):
    inter = box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0.0 else 0.0


def box_ios(a, b):
    inter = box_intersection(a, b)
    if inter <= 0.0:
        return 0.0
    denom = min(box_area(a), box_area(b))
    return inter / denom if denom > 0.0 else 0.0


def internal_cut_distance(box_xyxy, window_xyxy, img_width, img_height):
    x1, y1, x2, y2 = box_xyxy
    wx1, wy1, wx2, wy2 = window_xyxy
    dists = []
    if wx1 > 0:
        dists.append(max(0.0, x1 - wx1))
    if wy1 > 0:
        dists.append(max(0.0, y1 - wy1))
    if wx2 < img_width:
        dists.append(max(0.0, wx2 - x2))
    if wy2 < img_height:
        dists.append(max(0.0, wy2 - y2))
    return min(dists) if dists else math.inf


def bbox_to_xyxy(bbox):
    x, y, w, h = bbox
    return [x, y, x + w, y + h]


def is_ghost_suicide_for_gt(
    gt_xyxy,
    gt_class_id,
    crop_dets,
    base_dets,
    *,
    is_matched_after_fuse,
    match_conf=0.25,
    match_iou=0.5,
    ghost_min_conf=0.001,
):
    if is_matched_after_fuse:
        return False, None

    matching_crop_dets = [
        det
        for det in crop_dets
        if det["confidence"] >= match_conf
        and det["class_id"] == gt_class_id
        and box_iou(det["xyxy"], gt_xyxy) >= match_iou
    ]
    if not matching_crop_dets:
        return False, None

    ghost_dets = [
        det
        for det in base_dets
        if ghost_min_conf <= det["confidence"] < match_conf
        and det["class_id"] == gt_class_id
    ]
    if not ghost_dets:
        return False, None

    pairings = []
    for c_det in matching_crop_dets:
        best_ghost = None
        best_iou = 0.0
        for g_det in ghost_dets:
            iou_val = box_iou(c_det["xyxy"], g_det["xyxy"])
            if iou_val >= match_iou and iou_val >= best_iou:
                best_iou = iou_val
                best_ghost = g_det
        if best_ghost is None:
            return False, None
        pairings.append((c_det, best_ghost, best_iou))

    first_c, first_g, first_cg_iou = pairings[0]
    example = {
        "gt_xyxy": [round(float(v), 2) for v in gt_xyxy],
        "class_id": int(gt_class_id),
        "crop_det": first_c,
        "ghost_det": first_g,
        "crop_gt_iou": round(box_iou(first_c["xyxy"], gt_xyxy), 4),
        "crop_ghost_iou": round(first_cg_iou, 4),
    }
    return True, example


def compute_waterfall_counts(
    missed_by_image,
    windows_by_image,
    local_by_image,
    *,
    budget,
    coverage_fraction=0.5,
    ap_conf=0.001,
    match_conf=0.25,
    match_iou=0.5,
    recovered_count=0,
):
    n_missed = 0
    s2_covered = 0
    s3a_same_cls = 0
    s3a_wrong_cls = 0
    s3b_work = 0

    for img_id, missed_anns in missed_by_image.items():
        if not missed_anns:
            continue
        n_missed += len(missed_anns)
        windows = windows_by_image[img_id][:budget]
        covered_mask = coverage(missed_anns, windows, coverage_fraction)
        cov_anns = [ann for ann, is_cov in zip(missed_anns, covered_mask) if is_cov]
        if not cov_anns:
            continue
        s2_covered += len(cov_anns)
        crop_dets = [det for crop in local_by_image[img_id][:budget] for det in crop if det["confidence"] >= ap_conf]
        if not crop_dets:
            continue

        gt_boxes = np.asarray([bbox_to_xyxy(a["bbox"]) for a in cov_anns], dtype=np.float64)
        gt_cls = np.asarray([a["category_id"] - 1 for a in cov_anns], dtype=np.int64)
        dt_boxes = np.asarray([d["xyxy"] for d in crop_dets], dtype=np.float64)
        dt_cls = np.asarray([d["class_id"] for d in crop_dets], dtype=np.int64)
        dt_conf = np.asarray([d["confidence"] for d in crop_dets], dtype=np.float64)

        iw = np.minimum(gt_boxes[:, None, 2], dt_boxes[None, :, 2]) - np.maximum(gt_boxes[:, None, 0], dt_boxes[None, :, 0])
        ih = np.minimum(gt_boxes[:, None, 3], dt_boxes[None, :, 3]) - np.maximum(gt_boxes[:, None, 1], dt_boxes[None, :, 1])
        inter = np.clip(iw, 0.0, None) * np.clip(ih, 0.0, None)
        gt_area = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1])
        dt_area = (dt_boxes[:, 2] - dt_boxes[:, 0]) * (dt_boxes[:, 3] - dt_boxes[:, 1])
        union = gt_area[:, None] + dt_area[None, :] - inter
        hit = inter >= match_iou * np.maximum(union, 1e-12)

        same_cls_hit = hit & (gt_cls[:, None] == dt_cls[None, :])
        wrong_cls_hit = hit & (gt_cls[:, None] != dt_cls[None, :])
        work_hit = same_cls_hit & (dt_conf[None, :] >= match_conf)

        has_same = same_cls_hit.any(axis=1)
        has_wrong = wrong_cls_hit.any(axis=1)
        has_work = work_hit.any(axis=1)

        s3a_same_cls += int(has_same.sum())
        s3a_wrong_cls += int((~has_same & has_wrong).sum())
        s3b_work += int(has_work.sum())

    return {
        "n_missed": int(n_missed),
        "s2_covered": int(s2_covered),
        "s3a_crop_any_conf_same_cls": int(s3a_same_cls),
        "s3a_crop_any_conf_wrong_cls": int(s3a_wrong_cls),
        "s3b_crop_work_recognized": int(s3b_work),
        "s4_legacy_fused_recovered": int(recovered_count),
    }


def _matched_tiny_ids(gt, preds, cfg):
    at_work = {i: [d for d in rows if d["confidence"] >= cfg["match_conf"]] for i, rows in preds.items()}
    clean_gt, mapped, _ = prepare_visdrone_evaluation(gt, {"work": at_work}, category_id_map={k: k + 1 for k in range(10)})
    labels = _Labels(clean_gt)
    scales = {i: effective_scales(w, h, cfg["low_size"]) for i, (w, h) in labels.sizes.items()}
    work, _ = _partition_predictions(labels, mapped["work"], None)
    bands = [[0, np.inf], [0, np.nextafter(cfg["tiny_px"] ** 2, -np.inf)], [24 ** 2, np.inf]]
    with redirect_stdout(StringIO()):
        truth = _create_coco(labels, scales)
        point = _evaluate(truth, work, scales, bands, [cfg["match_iou"]], cfg["max_det"], ap=False)
    matched = _object_matches(point, bands[0], cfg["match_iou"])
    return {clean_gt["annotations"][i - 1]["id"] for i in matched if truth.anns[i]["area"] <= bands[1][1]}


def audit_split(split, cfg, ctcf_summary=None):
    gt = get_split(split, cfg)
    base_path = MULTIRES_OUT / f"raw-{split}-base.jsonl.gz"
    crop_path = MULTIRES_OUT / f"raw-{split}-C.jsonl.gz"

    base = {r["image_id"]: r["predictions"] for r in read_records(base_path)}
    raw_c = list(read_records(crop_path))

    images = {im["id"]: im for im in gt["images"]}
    all_gt = records(gt)
    clean_gt, _, _ = prepare_visdrone_evaluation(gt, {}, category_id_map={k: k + 1 for k in range(10)})
    all_gt_incl_crowd = {im["id"]: [] for im in gt["images"]}
    for ann in clean_gt["annotations"]:
        all_gt_incl_crowd[ann["image_id"]].append(ann)
    tiny = {i: tiny_set(all_gt[i], im, cfg) for i, im in images.items()}

    base_tiny_ids = _matched_tiny_ids(gt, base, cfg)
    missed = {i: [a for a in anns if a["id"] not in base_tiny_ids] for i, anns in tiny.items()}

    windows_by_image = {r["image_id"]: r["windows"] for r in raw_c}
    local_by_image = {r["image_id"]: r["local"] for r in raw_c}

    split_result = {
        "split": split,
        "images": len(gt["images"]),
        "total_tiny_gt": sum(len(v) for v in tiny.values()),
        "base_matched_tiny": len(base_tiny_ids),
        "n_missed": sum(len(v) for v in missed.values()),
        "budgets": {},
    }

    for budget in (2, 4, 8):
        fused_preds = {}
        det_to_window = {}
        for r in raw_c:
            img_id = r["image_id"]
            crop_dets = []
            for win, crop in zip(r["windows"][:budget], r["local"][:budget]):
                for det in crop:
                    det_to_window[id(det)] = win
                    crop_dets.append(det)
            fused_preds[img_id] = fuse_preserving(
                base[img_id],
                crop_dets,
                iou_threshold=cfg["fuse_iou"],
                max_det=cfg["max_det"],
            )

        fused_tiny_ids = _matched_tiny_ids(gt, fused_preds, cfg)
        recovered_count = len(fused_tiny_ids - base_tiny_ids)

        waterfall = compute_waterfall_counts(
            missed,
            windows_by_image,
            local_by_image,
            budget=budget,
            coverage_fraction=cfg["coverage_fraction"],
            ap_conf=cfg["ap_conf"],
            match_conf=cfg["match_conf"],
            match_iou=cfg["match_iou"],
            recovered_count=recovered_count,
        )
        if split == "official_val" and ctcf_summary is not None:
            key = f"C-{budget}"
            methods = ctcf_summary.get("methods", {})
            if "M1_upgrade" in methods and key in methods["M1_upgrade"]:
                waterfall["s4_m1_upgrade_recovered"] = int(methods["M1_upgrade"][key]["recovered"])
            if "M3_ctcf_full" in methods and key in methods["M3_ctcf_full"]:
                waterfall["s4_ctcf_recovered"] = int(methods["M3_ctcf_full"][key]["recovered"])
            elif key in methods and isinstance(methods[key], dict) and "recovered" in methods[key]:
                waterfall["s4_ctcf_recovered"] = int(methods[key]["recovered"])

        ghost_count = 0
        ghost_examples = []
        for img_id, missed_anns in missed.items():
            crop_dets = [det for crop in local_by_image[img_id][:budget] for det in crop]
            for ann in missed_anns:
                is_ghost, ex = is_ghost_suicide_for_gt(
                    bbox_to_xyxy(ann["bbox"]),
                    ann["category_id"] - 1,
                    crop_dets,
                    base[img_id],
                    is_matched_after_fuse=(ann["id"] in fused_tiny_ids),
                    match_conf=cfg["match_conf"],
                    match_iou=cfg["match_iou"],
                    ghost_min_conf=cfg["ap_conf"],
                )
                if is_ghost:
                    ghost_count += 1
                    if len(ghost_examples) < 5:
                        ex["image_id"] = int(img_id)
                        ex["annotation_id"] = int(ann["id"])
                        ghost_examples.append(ex)

        budget_entry = {
            "four_stage_waterfall": waterfall,
            "ghost_suicide_count": int(ghost_count),
            "ghost_suicide_examples": ghost_examples,
        }

        if budget in (4, 8):
            newly_added_work = 0
            newly_added_fp = 0
            cut_fp_count = 0
            ios_fp_count = 0
            for img_id in images:
                im = images[img_id]
                w_img, h_img = im["width"], im["height"]
                base_work = [d for d in base[img_id] if d["confidence"] >= cfg["match_conf"]]
                gt_anns = all_gt_incl_crowd[img_id]
                added = fused_preds[img_id][len(base[img_id]):]
                for det in added:
                    if det["confidence"] < cfg["match_conf"]:
                        continue
                    newly_added_work += 1
                    matches_gt = any(
                        ann["category_id"] - 1 == det["class_id"]
                        and (
                            box_iou(det["xyxy"], bbox_to_xyxy(ann["bbox"])) >= cfg["match_iou"]
                            if not ann.get("iscrowd")
                            else box_intersection(det["xyxy"], bbox_to_xyxy(ann["bbox"])) / max(box_area(det["xyxy"]), 1e-12) >= cfg["match_iou"]
                        )
                        for ann in gt_anns
                    )
                    if matches_gt:
                        continue
                    newly_added_fp += 1
                    win = det_to_window[id(det)]
                    if internal_cut_distance(det["xyxy"], win, w_img, h_img) <= 8.0:
                        cut_fp_count += 1
                    has_ios_fp = any(
                        box_iou(det["xyxy"], b["xyxy"]) < cfg["match_iou"]
                        and box_ios(det["xyxy"], b["xyxy"]) >= 0.6
                        for b in base_work
                    )
                    if has_ios_fp:
                        ios_fp_count += 1

            budget_entry["truncation_fp_audit"] = {
                "newly_added_work_boxes": int(newly_added_work),
                "newly_added_fp_boxes": int(newly_added_fp),
                "internal_cut_distance_le_8px": int(cut_fp_count),
                "low_iou_high_ios_ge_0_6_with_base": int(ios_fp_count),
            }

        split_result["budgets"][f"C-{budget}"] = budget_entry

    return split_result


def write_csv(summary, csv_path):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "split",
        "budget",
        "n_missed",
        "s2_covered",
        "s3a_crop_any_conf_same_cls",
        "s3a_crop_any_conf_wrong_cls",
        "s3b_crop_work_recognized",
        "s4_legacy_fused_recovered",
        "s4_ctcf_recovered",
        "ghost_suicide_count",
        "newly_added_work_boxes",
        "newly_added_fp_boxes",
        "internal_cut_distance_le_8px",
        "low_iou_high_ios_ge_0_6_with_base",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for split in ("parameters", "official_val"):
            sdata = summary["splits"][split]
            for bkey in ("C-2", "C-4", "C-8"):
                bdata = sdata["budgets"][bkey]
                wf = bdata["four_stage_waterfall"]
                trunc = bdata.get("truncation_fp_audit", {})
                writer.writerow(
                    {
                        "split": split,
                        "budget": bkey,
                        "n_missed": wf["n_missed"],
                        "s2_covered": wf["s2_covered"],
                        "s3a_crop_any_conf_same_cls": wf["s3a_crop_any_conf_same_cls"],
                        "s3a_crop_any_conf_wrong_cls": wf["s3a_crop_any_conf_wrong_cls"],
                        "s3b_crop_work_recognized": wf["s3b_crop_work_recognized"],
                        "s4_legacy_fused_recovered": wf["s4_legacy_fused_recovered"],
                        "s4_ctcf_recovered": wf.get("s4_ctcf_recovered", ""),
                        "ghost_suicide_count": bdata["ghost_suicide_count"],
                        "newly_added_work_boxes": trunc.get("newly_added_work_boxes", ""),
                        "newly_added_fp_boxes": trunc.get("newly_added_fp_boxes", ""),
                        "internal_cut_distance_le_8px": trunc.get("internal_cut_distance_le_8px", ""),
                        "low_iou_high_ios_ge_0_6_with_base": trunc.get("low_iou_high_ios_ge_0_6_with_base", ""),
                    }
                )


def plot_waterfall(summary, png_path):
    png_path.parent.mkdir(parents=True, exist_ok=True)
    stages = [
        ("n_missed", "S1: Missed Tiny GT"),
        ("s2_covered", "S2: Covered (>=50%)"),
        ("s3a_crop_any_conf_same_cls", "S3a: Crop Any-Conf\n(>=0.001, Same Cls)"),
        ("s3b_crop_work_recognized", "S3b: Crop Work-Conf\n(>=0.25, Same Cls)"),
        ("s4_legacy_fused_recovered", "S4: Legacy Fused\nRecovered"),
    ]
    budgets = ["C-2", "C-4", "C-8"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
    for ax, split in zip(axes, ("parameters", "official_val")):
        sdata = summary["splits"][split]
        x = list(range(len(stages)))
        width = 0.25
        for idx, bkey in enumerate(budgets):
            wf = sdata["budgets"][bkey]["four_stage_waterfall"]
            vals = [wf[k] for k, _ in stages]
            offsets = [xi + (idx - 1) * width for xi in x]
            bars = ax.bar(offsets, vals, width=width, label=bkey, color=colors[idx], edgecolor="white")
            for bar, val in zip(bars, vals):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(vals) * 0.012,
                    str(val),
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        title_name = "Parameters Split" if split == "parameters" else "Official Val Split"
        ax.set_title(f"{title_name} (N_missed={sdata['n_missed']})", fontsize=11, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([label for _, label in stages], fontsize=8.5)
        ax.set_ylabel("Tiny GT Count", fontsize=9.5)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, fontsize=8.5, loc="upper right")
        ax.set_ylim(0, sdata["n_missed"] * 1.15)

    fig.suptitle("Four-Stage Tiny-Object Loss Waterfall (Branch C, Legacy Fusion)", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(png_path, dpi=200)
    plt.close(fig)


def run_audit(out_dir=DEFAULT_OUT):
    cfg = read_json(ROOT / "configs/multi_resolution.json")
    ctcf_summary = read_json(CTCF_DETECTION_PATH) if CTCF_DETECTION_PATH.exists() else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "config": {
            "low_size": cfg["low_size"],
            "tiny_px": cfg["tiny_px"],
            "match_conf": cfg["match_conf"],
            "ap_conf": cfg["ap_conf"],
            "match_iou": cfg["match_iou"],
            "fuse_iou": cfg["fuse_iou"],
            "max_det": cfg["max_det"],
            "coverage_fraction": cfg["coverage_fraction"],
        },
        "splits": {},
    }
    for split in ("parameters", "official_val"):
        summary["splits"][split] = audit_split(split, cfg, ctcf_summary=ctcf_summary)

    save_json(out_dir / "waterfall_summary.json", summary)
    write_csv(summary, out_dir / "waterfall_table.csv")
    plot_waterfall(summary, out_dir / "waterfall_legacy.png")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    summary = run_audit(args.out_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
