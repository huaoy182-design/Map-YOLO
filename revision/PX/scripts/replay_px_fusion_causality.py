"""PX Section 4.3 Cached-Candidate Fusion Replay & Counterfactual Causality Audit.

Replays runs/multiresolution/raw-{split}-base.jsonl.gz and raw-{split}-C.jsonl.gz
to:
1. Verify exact per-GT-ID waterfall counts (18,414 / 16,000 / 9,389 / 3,664 / 2,201 / 2,466).
2. Decompose set differences (legacy-only vs CTCF-only vs both).
3. Trace the exact causal mechanism of all 1,463 legacy-fusion losses in fuse_preserving
   (suppressor source, confidence, IoU, insertion order, match ID, max_det=500 truncation).
4. Run counterfactual replays on the EXACT same candidates:
   - Legacy fuse_preserving (full base)
   - Counterfactual A: fuse_preserving with ONLY sub-threshold (<0.25) overlapping base boxes removed
   - Counterfactual B: fuse_preserving with ALL sub-threshold (<0.25) base boxes removed before crop merge (re-appended after)
   - Standard score-descending class-aware NMS (IoU 0.5)
   - Weighted Boxes Fusion (WBF, IoU 0.5, Solovyev et al. 2021)
   - Old CTCF (M1 upgrade, M2 trunc+scale, M3 full)
   - CTCF-Confirm (unrefined)
   - CTCF-Soft (M3 + Soft Refine)
   - CTCF-Confirm + Soft Refine
"""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from audit_loss_waterfall import _matched_tiny_ids, bbox_to_xyxy, box_iou, compute_waterfall_counts
from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.ctcf_refine_v2 import SoftRefineConfig, fuse_ctcf_refine_v2
from map_yolo.dual_branch import fuse_preserving
from run_multires_detection import evaluate as eval_multires, read_records
from stage4_common import read_json
from study_multires import OUT as MULTIRES_OUT, coverage, get_split, records, tiny_set

OUT_DIR = ROOT / "revision/PX/results/fusion_causality_replay"
SOFT_CFG = SoftRefineConfig(alpha=0.5, refine_iou=0.65, refine_conf_margin=-0.05, min_cut_px=0.0)


def standard_nms(base, crop_dets, *, iou_thr=0.5, max_det=500):
    """Standard class-aware score-descending NMS over union of base and crop detections."""
    all_dets = list(base) + list(crop_dets)
    if not all_dets:
        return []
    by_cls = defaultdict(list)
    for idx, d in enumerate(all_dets):
        by_cls[d["class_id"]].append((d["confidence"], -idx, d))
    kept = []
    for cls_id, items in by_cls.items():
        items.sort(key=lambda t: (-t[0], -t[1]))
        boxes = np.asarray([it[2]["xyxy"] for it in items], dtype=np.float64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        suppressed = np.zeros(len(items), dtype=bool)
        for i in range(len(items)):
            if suppressed[i]:
                continue
            kept.append(items[i][2])
            if i + 1 < len(items):
                rem = boxes[i + 1 :]
                iw = np.minimum(boxes[i, 2], rem[:, 2]) - np.maximum(boxes[i, 0], rem[:, 0])
                ih = np.minimum(boxes[i, 3], rem[:, 3]) - np.maximum(boxes[i, 1], rem[:, 1])
                inter = np.clip(iw, 0.0, None) * np.clip(ih, 0.0, None)
                union = areas[i] + areas[i + 1 :] - inter
                suppressed[i + 1 :] |= (inter >= iou_thr * np.maximum(union, 1e-12))
    kept.sort(key=lambda d: -d["confidence"])
    return kept[:max_det]


def weighted_boxes_fusion(base, local_windows, *, iou_thr=0.5, max_det=500, n_models=2):
    """Vectorized class-aware Weighted Boxes Fusion (Solovyev et al., 2021) on base + crop candidates."""
    all_dets = [(d, 0) for d in base]
    for w_idx, crop in enumerate(local_windows, 1):
        for d in crop:
            all_dets.append((d, w_idx))
    if not all_dets:
        return []

    by_cls = defaultdict(list)
    for d, src in all_dets:
        by_cls[d["class_id"]].append((float(d["confidence"]), d["xyxy"], src))

    fused_out = []
    for cls_id, items in by_cls.items():
        items.sort(key=lambda t: -t[0])
        n = len(items)
        scores = np.array([t[0] for t in items], dtype=np.float64)
        boxes = np.array([t[1] for t in items], dtype=np.float64)
        srcs = np.array([t[2] for t in items], dtype=np.int32)

        # Preallocate cluster arrays (at most n clusters)
        c_boxes = np.empty((n, 4), dtype=np.float64)
        c_areas = np.empty(n, dtype=np.float64)
        c_wsum = np.empty(n, dtype=np.float64)
        c_src_scores: list[dict[int, float]] = []
        n_c = 0

        for i in range(n):
            b = boxes[i]
            s = scores[i]
            src = int(srcs[i])
            b_area = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
            best_c = -1
            if n_c > 0:
                cb = c_boxes[:n_c]
                iw = np.minimum(b[2], cb[:, 2]) - np.maximum(b[0], cb[:, 0])
                ih = np.minimum(b[3], cb[:, 3]) - np.maximum(b[1], cb[:, 1])
                inter = np.maximum(0.0, iw) * np.maximum(0.0, ih)
                union = b_area + c_areas[:n_c] - inter
                ious = np.where(union > 1e-12, inter / np.maximum(union, 1e-12), 0.0)
                idx = int(np.argmax(ious))
                if ious[idx] >= iou_thr:
                    best_c = idx
            if best_c == -1:
                c_boxes[n_c] = b
                c_areas[n_c] = b_area
                c_wsum[n_c] = s
                c_src_scores.append({src: s})
                n_c += 1
            else:
                old_w = c_wsum[best_c]
                new_w = old_w + s
                if new_w > 0.0:
                    nb = (c_boxes[best_c] * old_w + b * s) / new_w
                    c_boxes[best_c] = nb
                    c_areas[best_c] = max(0.0, (nb[2] - nb[0]) * (nb[3] - nb[1]))
                c_wsum[best_c] = new_w
                sd = c_src_scores[best_c]
                if s > sd.get(src, -1.0):
                    sd[src] = s

        for ci in range(n_c):
            vals = c_src_scores[ci].values()
            score = sum(vals) / max(n_models, len(vals))
            fused_out.append({
                "xyxy": c_boxes[ci].tolist(),
                "confidence": float(min(1.0, score)),
                "class_id": cls_id,
            })

    fused_out.sort(key=lambda d: -d["confidence"])
    return fused_out[:max_det]


def trace_legacy_fuse_preserving(base, crop_dets, *, iou_threshold=0.5, max_det=500):
    """Exact mirror of fuse_preserving() that logs every rejection reason and suppressor."""
    result = list(base)
    kept_meta = []
    by_cls = defaultdict(list)
    for idx, d in enumerate(result):
        meta = {"source": "base", "order_idx": idx, "det": d}
        kept_meta.append(meta)
        by_cls[d["class_id"]].append(meta)

    decisions = {}  # id(det) -> dict
    ranked = sorted(enumerate(crop_dets), key=lambda t: (-t[1]["confidence"], t[0]))
    for rank_idx, (orig_idx, det) in enumerate(ranked):
        if len(result) >= max_det:
            decisions[id(det)] = {
                "status": "truncated_max_det",
                "crop_rank": rank_idx,
                "crop_conf": float(det["confidence"]),
                "suppressor": None,
            }
            continue
        box = det["xyxy"]
        cls_id = det["class_id"]
        suppressor = None
        sup_iou = 0.0
        for other in by_cls[cls_id]:
            iou_v = box_iou(box, other["det"]["xyxy"])
            if iou_v >= iou_threshold:
                suppressor = other
                sup_iou = iou_v
                break
        if suppressor is not None:
            decisions[id(det)] = {
                "status": "suppressed",
                "crop_rank": rank_idx,
                "crop_conf": float(det["confidence"]),
                "suppressor_source": suppressor["source"],
                "suppressor_order_idx": suppressor["order_idx"],
                "suppressor_conf": float(suppressor["det"]["confidence"]),
                "suppressor_iou": float(sup_iou),
                "suppressor_xyxy": [round(float(v), 2) for v in suppressor["det"]["xyxy"]],
            }
            continue
        meta = {"source": "crop", "order_idx": len(result), "det": det}
        result.append(det)
        kept_meta.append(meta)
        by_cls[cls_id].append(meta)
        decisions[id(det)] = {
            "status": "kept",
            "crop_rank": rank_idx,
            "crop_conf": float(det["confidence"]),
            "fused_order_idx": meta["order_idx"],
        }
    return result, decisions


def fuse_preserving_counterfactual_remove_subthresh(base, crop_dets, *, match_conf=0.25, iou_threshold=0.5, max_det=500, reappend_subthresh=True):
    """Counterfactual: remove sub-threshold base boxes (<match_conf) from blocking crops."""
    work_base = [d for d in base if d["confidence"] >= match_conf]
    low_base = [d for d in base if d["confidence"] < match_conf]
    merged = fuse_preserving(work_base, crop_dets, iou_threshold=iou_threshold, max_det=max_det)
    if reappend_subthresh and len(merged) < max_det:
        # Append non-duplicate sub-threshold base boxes after crops so low-conf AP tail is preserved
        merged = fuse_preserving(merged, low_base, iou_threshold=iou_threshold, max_det=max_det)
    merged.sort(key=lambda d: -d["confidence"])
    return merged[:max_det]


def load_ctcf_config(stage_name: str, frozen_ctcf: dict) -> FusionConfig:
    raw = dict(frozen_ctcf["selected"][stage_name]["config"])
    if raw.get("tau_by_budget") is not None:
        raw["tau_by_budget"] = {int(k): float(v) for k, v in raw["tau_by_budget"].items()}
    return FusionConfig(**raw)


def _fuse_one_image(args):
    img_id, shape, b_dets, wins, loc, budget, cfg, cfgs_dict = args
    flat_crops = [d for crop in loc for d in crop]
    leg_fused, leg_dec_by_idx = _trace_legacy_by_idx(b_dets, flat_crops, iou_threshold=cfg["fuse_iou"], max_det=cfg["max_det"])
    out = {
        "Base_640": b_dets,
        "Legacy_fuse_preserving": leg_fused,
        "CF_Legacy_NoSubthreshBase_Reappend": fuse_preserving_counterfactual_remove_subthresh(
            b_dets, flat_crops, match_conf=cfg["match_conf"], iou_threshold=cfg["fuse_iou"], max_det=cfg["max_det"], reappend_subthresh=True
        ),
        "CF_Legacy_NoSubthreshBase_Drop": fuse_preserving_counterfactual_remove_subthresh(
            b_dets, flat_crops, match_conf=cfg["match_conf"], iou_threshold=cfg["fuse_iou"], max_det=cfg["max_det"], reappend_subthresh=False
        ),
        "Standard_NMS_0.5": standard_nms(b_dets, flat_crops, iou_thr=cfg["fuse_iou"], max_det=cfg["max_det"]),
        "WBF_0.5": weighted_boxes_fusion(b_dets, loc, iou_thr=cfg["fuse_iou"], max_det=cfg["max_det"]),
        "CTCF_M1_upgrade": fuse_ctcf(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m1"]),
        "CTCF_M2_trunc_scale": fuse_ctcf(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m2"]),
        "CTCF_M3_Old": fuse_ctcf(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m3"]),
        "CTCF_M3_Old_PMO": fuse_ctcf(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m3_pmo"]),
        "CTCF_M3_Confirm": fuse_ctcf(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m3_confirm"]),
        "CTCF_M3_Old_Soft": fuse_ctcf_refine_v2(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m3_pmo"], soft_cfg=SOFT_CFG),
        "CTCF_M3_Confirm_Soft": fuse_ctcf_refine_v2(b_dets, loc, wins, shape, budget=budget, config=cfgs_dict["m3_confirm"], soft_cfg=SOFT_CFG),
    }
    return img_id, out, leg_dec_by_idx


def _trace_legacy_by_idx(base, crop_dets, *, iou_threshold=0.5, max_det=500):
    """Exact mirror of fuse_preserving keyed by crop index (picklable across workers)."""
    result = list(base)
    by_cls = defaultdict(list)
    for idx, d in enumerate(result):
        by_cls[d["class_id"]].append({"source": "base", "order_idx": idx, "det": d})
    decisions = {}
    ranked = sorted(enumerate(crop_dets), key=lambda t: (-t[1]["confidence"], t[0]))
    for rank_idx, (orig_idx, det) in enumerate(ranked):
        if len(result) >= max_det:
            decisions[orig_idx] = {"status": "truncated_max_det", "crop_rank": rank_idx, "crop_conf": float(det["confidence"])}
            continue
        box = det["xyxy"]
        suppressor = None
        sup_iou = 0.0
        for other in by_cls[det["class_id"]]:
            iou_v = box_iou(box, other["det"]["xyxy"])
            if iou_v >= iou_threshold:
                suppressor = other
                sup_iou = iou_v
                break
        if suppressor is not None:
            decisions[orig_idx] = {
                "status": "suppressed",
                "crop_rank": rank_idx,
                "crop_conf": float(det["confidence"]),
                "suppressor_source": suppressor["source"],
                "suppressor_order_idx": suppressor["order_idx"],
                "suppressor_conf": float(suppressor["det"]["confidence"]),
                "suppressor_iou": float(sup_iou),
            }
            continue
        meta = {"source": "crop", "order_idx": len(result), "det": det}
        result.append(det)
        by_cls[det["class_id"]].append(meta)
        decisions[orig_idx] = {"status": "kept", "crop_rank": rank_idx, "crop_conf": float(det["confidence"]), "fused_order_idx": meta["order_idx"]}
    return result, decisions


def eval_suite(gt, preds_by_method, cfg, base_tiny_ids):
    out = {}
    n_imgs = len(gt["images"])
    for m, mp in preds_by_method.items():
        res = eval_multires(gt, mp, cfg)
        tiny_ids = set(res["tiny_ids"])
        recovered = len(tiny_ids - base_tiny_ids)
        lost = len(base_tiny_ids - tiny_ids)
        out[m] = {
            "all_ap50_95": res["all"]["ap50_95"],
            "all_ap50": res["all"]["ap50"],
            "tiny_ap50_95": res["tiny"]["ap50_95"],
            "tiny_ap50": res["tiny"]["ap50"],
            "regular_ap50_95": res["regular"]["ap50_95"],
            "tiny_recall": res["tiny"]["recall"],
            "tiny_precision": res["tiny"]["precision"],
            "tiny_fp_per_image": res["tiny"]["false_positives"] / n_imgs,
            "all_fp_per_image": res["all"]["false_positives"] / n_imgs,
            "tiny_matched": len(tiny_ids),
            "recovered": recovered,
            "lost": lost,
            "tiny_matched_ids": tiny_ids,
        }
    return out


def run_replay(split="official_val", budget=8):
    cfg = read_json(ROOT / "configs/multi_resolution.json")
    frozen_ctcf = read_json(ROOT / "runs/step1_ctcf/frozen-ctcf-config.json")
    gt = get_split(split, cfg)
    base_path = MULTIRES_OUT / f"raw-{split}-base.jsonl.gz"
    crop_path = MULTIRES_OUT / f"raw-{split}-C.jsonl.gz"

    base = {r["image_id"]: r["predictions"] for r in read_records(base_path)}
    raw_c = list(read_records(crop_path))
    images = {im["id"]: im for im in gt["images"]}
    all_gt = records(gt)
    tiny = {i: tiny_set(all_gt[i], im, cfg) for i, im in images.items()}

    base_tiny_ids = _matched_tiny_ids(gt, base, cfg)
    missed = {i: [a for a in anns if a["id"] not in base_tiny_ids] for i, anns in tiny.items()}
    windows_by_image = {r["image_id"]: r["windows"] for r in raw_c}
    local_by_image = {r["image_id"]: r["local"] for r in raw_c}

    cfg_m1 = load_ctcf_config("M1_upgrade", frozen_ctcf)
    cfg_m2 = load_ctcf_config("M2_trunc_scale", frozen_ctcf)
    cfg_m3 = load_ctcf_config("M3_ctcf_full", frozen_ctcf)
    cfg_m3_pmo = replace(cfg_m3, protect_match_order=True)
    cfg_m3_confirm = replace(cfg_m3, confirm_protected=True, protect_match_order=True)

    cfgs_dict = {"m1": cfg_m1, "m2": cfg_m2, "m3": cfg_m3, "m3_pmo": cfg_m3_pmo, "m3_confirm": cfg_m3_confirm}
    methods = defaultdict(dict)
    legacy_decisions_by_img = {}
    work_items = [
        (r["image_id"], (images[r["image_id"]]["height"], images[r["image_id"]]["width"]),
         base[r["image_id"]], r["windows"][:budget], r["local"][:budget], budget, cfg, cfgs_dict)
        for r in raw_c
    ]
    print(f"[Replay] Loaded {len(work_items)} images for {split} C-{budget}; fusing in parallel (6 workers)...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        for idx_r, (img_id, out_map, leg_dec) in enumerate(ex.map(_fuse_one_image, work_items, chunksize=8), 1):
            for mname, dets in out_map.items():
                methods[mname][img_id] = dets
            legacy_decisions_by_img[img_id] = leg_dec
            if idx_r % 150 == 0 or idx_r == len(work_items):
                print(f"  Fused {idx_r}/{len(work_items)} images", flush=True)

    print("[Replay] Evaluating all methods via frozen COCO/VisDrone evaluator...", flush=True)
    metrics = eval_suite(gt, methods, cfg, base_tiny_ids)

    # Exact waterfall & set comparison
    leg_ids = metrics["Legacy_fuse_preserving"]["tiny_matched_ids"]
    ctcf_ids = metrics["CTCF_M3_Old"]["tiny_matched_ids"]
    cf_ids = metrics["CF_Legacy_NoSubthreshBase_Reappend"]["tiny_matched_ids"]
    nms_ids = metrics["Standard_NMS_0.5"]["tiny_matched_ids"]
    leg_rec_ids = leg_ids - base_tiny_ids
    ctcf_rec_ids = ctcf_ids - base_tiny_ids
    cf_rec_ids = cf_ids - base_tiny_ids
    nms_rec_ids = nms_ids - base_tiny_ids

    wf = compute_waterfall_counts(
        missed, windows_by_image, local_by_image,
        budget=budget, coverage_fraction=cfg["coverage_fraction"],
        ap_conf=cfg["ap_conf"], match_conf=cfg["match_conf"], match_iou=cfg["match_iou"],
        recovered_count=len(leg_rec_ids),
    )

    # Exact causal trace of ALL targets in S3b (crop_work_recognized) that were NOT in leg_rec_ids!
    cause_counter = Counter()
    detailed_losses = []
    s3b_gt_ids = set()
    for img_id, missed_anns in missed.items():
        if not missed_anns:
            continue
        wins = windows_by_image[img_id][:budget]
        cov_mask = coverage(missed_anns, wins, cfg["coverage_fraction"])
        cov_anns = [a for a, c in zip(missed_anns, cov_mask) if c]
        if not cov_anns:
            continue
        flat_crops = [d for crop in local_by_image[img_id][:budget] for d in crop]
        dec_map = legacy_decisions_by_img[img_id]

        for ann in cov_anns:
            gt_box = bbox_to_xyxy(ann["bbox"])
            gt_cls = ann["category_id"] - 1
            matching_work_crops = [
                (ci, d) for ci, d in enumerate(flat_crops)
                if d["confidence"] >= cfg["match_conf"]
                and d["class_id"] == gt_cls
                and box_iou(d["xyxy"], gt_box) >= cfg["match_iou"]
            ]
            if not matching_work_crops:
                continue
            s3b_gt_ids.add(ann["id"])
            if ann["id"] in leg_rec_ids:
                continue

            # Classify why EVERY matching_work_crop failed to match this GT in legacy fused output!
            matching_work_crops.sort(key=lambda t: -t[1]["confidence"])
            best_ci, best_crop = matching_work_crops[0]
            per_crop_causes = []
            for ci, cd in matching_work_crops:
                info = dec_map[ci]
                if info["status"] == "kept":
                    per_crop_causes.append("kept_but_unmatched_in_eval")
                elif info["status"] == "truncated_max_det":
                    per_crop_causes.append("truncated_max_det_500")
                elif info["status"] == "suppressed":
                    if info["suppressor_source"] == "base":
                        if info["suppressor_conf"] < cfg["match_conf"]:
                            per_crop_causes.append("suppressed_by_subthresh_base_in_base_first_order")
                        else:
                            per_crop_causes.append("suppressed_by_working_base")
                    else:
                        per_crop_causes.append("suppressed_by_higher_conf_crop")

            # Primary cause for this GT (priority: if ANY matching crop was kept -> eval matching conflict;
            # else if ALL suppressed by subthresh base -> pure subthresh base suppression; etc.)
            if "kept_but_unmatched_in_eval" in per_crop_causes:
                primary = "kept_but_unmatched_in_eval"
            elif all(c == "suppressed_by_subthresh_base_in_base_first_order" for c in per_crop_causes):
                primary = "all_crops_suppressed_by_subthresh_base"
            elif "suppressed_by_subthresh_base_in_base_first_order" in per_crop_causes:
                primary = "mixed_subthresh_base_and_other_suppression"
            elif all(c == "truncated_max_det_500" for c in per_crop_causes):
                primary = "truncated_max_det_500"
            elif "suppressed_by_working_base" in per_crop_causes:
                primary = "suppressed_by_working_base"
            else:
                primary = "suppressed_by_higher_conf_crop"

            cause_counter[primary] += 1
            best_info = dec_map[best_ci]
            detailed_losses.append({
                "image_id": int(img_id),
                "gt_id": int(ann["id"]),
                "gt_class_id": int(gt_cls),
                "primary_cause": primary,
                "n_matching_work_crops": len(matching_work_crops),
                "best_crop_conf": round(float(best_crop["confidence"]), 4),
                "best_crop_gt_iou": round(float(box_iou(best_crop["xyxy"], gt_box)), 4),
                "best_crop_status": best_info["status"],
                "best_suppressor_source": best_info.get("suppressor_source", ""),
                "best_suppressor_conf": round(float(best_info["suppressor_conf"]), 4) if "suppressor_conf" in best_info else "",
                "best_suppressor_iou": round(float(best_info["suppressor_iou"]), 4) if "suppressor_iou" in best_info else "",
                "best_suppressor_order_idx": best_info.get("suppressor_order_idx", ""),
                "recovered_by_cf_no_subthresh": ann["id"] in cf_rec_ids,
                "recovered_by_standard_nms": ann["id"] in nms_rec_ids,
                "recovered_by_ctcf_m3": ann["id"] in ctcf_rec_ids,
            })

    # Clean JSON-serializable summary table
    summary_rows = []
    for name, m in metrics.items():
        row = {k: v for k, v in m.items() if k != "tiny_matched_ids"}
        row["method"] = name
        summary_rows.append(row)

    causality_report = {
        "split": split,
        "budget": budget,
        "waterfall_verified": wf,
        "s3b_work_recognized_gt_ids": len(s3b_gt_ids),
        "legacy_recovered": len(leg_rec_ids),
        "legacy_recovered_outside_s3b": len(leg_rec_ids - s3b_gt_ids),
        "s3b_not_recovered_by_legacy": len(s3b_gt_ids - leg_rec_ids),
        "set_comparison_legacy_vs_ctcf_m3": {
            "both_recovered": len(leg_rec_ids & ctcf_rec_ids),
            "only_legacy_recovered": len(leg_rec_ids - ctcf_rec_ids),
            "only_ctcf_m3_recovered": len(ctcf_rec_ids - leg_rec_ids),
            "cf_no_subthresh_recovered": len(cf_rec_ids),
            "cf_recovers_of_legacy_lost_s3b": len((s3b_gt_ids - leg_rec_ids) & cf_rec_ids),
            "standard_nms_recovered": len(nms_rec_ids),
            "standard_nms_recovers_of_legacy_lost_s3b": len((s3b_gt_ids - leg_rec_ids) & nms_rec_ids),
            "standard_nms_lost_base_matches": metrics["Standard_NMS_0.5"]["lost"],
        },
        "legacy_loss_exact_causal_breakdown": dict(cause_counter),
        "summary_methods": summary_rows,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"replay_{split}_C{budget}"
    (OUT_DIR / f"{stem}.json").write_text(json.dumps(causality_report, indent=2) + "\n", encoding="utf-8")
    with (OUT_DIR / f"{stem}_methods.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["method", "all_ap50_95", "all_ap50", "tiny_ap50_95", "tiny_ap50", "regular_ap50_95",
                  "tiny_recall", "tiny_precision", "tiny_fp_per_image", "all_fp_per_image",
                  "tiny_matched", "recovered", "lost"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)
    if detailed_losses:
        with (OUT_DIR / f"{stem}_loss_trace.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(detailed_losses[0]))
            w.writeheader()
            w.writerows(detailed_losses)

    print(f"=== {split} C-{budget} ===")
    print("Waterfall:", wf)
    print("Causal breakdown of S3b losses:", dict(cause_counter))
    print("Set comparison:", causality_report["set_comparison_legacy_vs_ctcf_m3"])
    print("\nMethod comparison:")
    for r in summary_rows:
        print(
            f"  {r['method']:34s} | AllAP={r['all_ap50_95']*100:5.2f} | TinyAP={r['tiny_ap50_95']*100:5.2f} | "
            f"RegAP={r['regular_ap50_95']*100:5.2f} | TinyR={r['tiny_recall']*100:5.2f} | "
            f"TinyFP/im={r['tiny_fp_per_image']:5.2f} | Rec={r['recovered']:4d} | Lost={r['lost']:3d}"
        )


def main():
    run_replay("official_val", 8)
    run_replay("official_val", 4)


if __name__ == "__main__":
    main()
