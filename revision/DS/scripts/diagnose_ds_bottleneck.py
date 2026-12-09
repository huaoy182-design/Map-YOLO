"""DS Section 3.3 Bottleneck Audit ('Selected but Missed'), Selector Controls, and Inference Disjoint Toggle.

Produces:
1. Per-GT-ID diagnostic records (2x2 contingency table: selected/unselected x detected/missed, scene-stratified).
2. Mutually exclusive failure taxonomy for 'selected & missed' tiny targets.
3. Marginal M=5 -> M=8 gain/loss decomposition.
4. Identical-budget selector control comparison:
   - Random tiles (seed 42)
   - Train-pool empirical spatial prior (zero eval leakage!)
   - Learned density-rank gate (DS-Rank)
   - Oracle GT density top-M (offline upper bound only)
5. Inference-only spatial-disjoint toggle (disjoint_global_p4=True vs False) on the same weights.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import numpy as np
import torch

from benchmark_controlled_fusion_and_testdev import _decode
from eval_route3_dual_scale import gate_hits_256, load_ema_detector
from eval_route3_fovea_p2 import load_split, postprocess, score_predictions
from map_yolo.dual_scale_sparse import (
    GLOBAL_P4_ANCHORS,
    INFERENCE_BUDGETS,
    INPUT_SHAPE,
    NUM_TILES,
    TILE_COLUMNS,
    TILE_PX,
    TILE_ROWS,
    DualScaleOutput,
)
from map_yolo.fovea_p2_train import Stage4FoveaDataset, letterbox
from map_yolo.visdrone import effective_scales
from run_route_b_final_benchmark import (
    FinalQuality,
    FrameCache,
    _fusion_config,
    _rows,
    _validate_freeze,
)
from train_route3_fovea_p2 import DATASET

OUT_DIR = ROOT / "revision/DS/results/bottleneck_audit"
DEFAULT_CKPT = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/last.pt"


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    iw = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    ih = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(iw, 0.0, None) * np.clip(ih, 0.0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ba = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa[:, None] + ba[None, :] - inter, 1e-12)


def compute_train_pool_spatial_prior() -> list[int]:
    """Rank the 15 (3x5) tiles purely by tiny-object frequency on the frozen Stage-4 train_pool."""
    ds = Stage4FoveaDataset(DATASET, "train", augment=False)
    counts = np.zeros(NUM_TILES, dtype=np.float64)
    for idx in range(len(ds.images)):
        img, targets = ds._load(idx)
        if not len(targets):
            continue
        h, w = img.shape[:2]
        _, gain, (left, top), _ = letterbox(img, INPUT_SHAPE)
        rw, rh = round(w * gain), round(h * gain)
        sx, sy = rw / w, rh / h
        for row in targets:
            if int(row[0]) == 10:  # ignore class
                continue
            x1, y1, x2, y2 = row[1] * sx + left, row[2] * sy + top, row[3] * sx + left, row[4] * sy + top
            side = np.sqrt(max(0.0, (x2 - x1) * (y2 - y1)))
            if side <= 24.0:  # tiny <= 12px@640 -> <=24px@1280
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                tx = int(min(max(cx // TILE_PX, 0), TILE_COLUMNS - 1))
                ty = int(min(max(cy // TILE_PX, 0), TILE_ROWS - 1))
                counts[ty * TILE_COLUMNS + tx] += 1.0
    order = np.argsort(-counts).tolist()
    return order


def forward_with_custom_tiles(model, tensor: torch.Tensor, tile_indices: torch.Tensor, *, disjoint: bool = True) -> DualScaleOutput:
    """Run DualScaleSparseDetector with specified tile_indices and optional disjoint toggle."""
    import torch.nn.functional as F
    from map_yolo.dual_scale_sparse import GLOBAL_SHAPE

    global_image = F.interpolate(tensor, size=GLOBAL_SHAPE, mode="bilinear", align_corners=False)
    global_outputs = model._run_layers(global_image, 23)
    head = model.model[-1]
    global_features = [global_outputs[i] for i in head.f]
    global_raw = head.forward_head(global_features, **head.one2many)
    logits = model.gate(global_features[0])

    if tile_indices is None:
        tile_indices = logits.topk(model.budget, dim=1, sorted=False).indices
    drop_global_p4 = model._drop_global_p4_mask(tile_indices) if disjoint else torch.zeros(
        (tensor.shape[0], GLOBAL_P4_ANCHORS), device=tensor.device, dtype=torch.bool
    )
    sparse_p3, sparse_p4 = model._sparse_predictions(tensor, tile_indices)
    return DualScaleOutput(global_raw, sparse_p3, sparse_p4, logits, tile_indices, drop_global_p4)


def one_to_one_match_image(gt_anns, dets, *, conf_thr=0.25, iou_thr=0.5):
    """Exact greedy score-descending class-aware one-to-one matching for a single image."""
    work = [d for d in dets if d["confidence"] >= conf_thr]
    work.sort(key=lambda d: -d["confidence"])
    matched_gt = {}  # ann_id -> (det, iou)
    by_cls = defaultdict(list)
    for ann in gt_anns:
        x, y, w, h = ann["bbox"]
        by_cls[ann["category_id"] - 1].append((ann["id"], np.array([x, y, x + w, y + h], dtype=np.float64)))
    for d in work:
        c = d["class_id"]
        cands = by_cls.get(c)
        if not cands:
            continue
        dbox = np.array(d["xyxy"], dtype=np.float64)[None, :]
        unmatched = [(aid, gbox) for aid, gbox in cands if aid not in matched_gt]
        if not unmatched:
            continue
        gboxes = np.stack([g for _, g in unmatched], axis=0)
        ious = box_iou_matrix(dbox, gboxes)[0]
        best_i = int(np.argmax(ious))
        if ious[best_i] >= iou_thr:
            matched_gt[unmatched[best_i][0]] = (d, float(ious[best_i]))
    return matched_gt


def tile_and_edge_distance(bbox_xywh, gains, pad):
    x, y, w, h = bbox_xywh
    cx = (x + 0.5 * w) * gains[1] + pad[0]
    cy = (y + 0.5 * h) * gains[0] + pad[1]
    tx = int(min(max(cx // TILE_PX, 0), TILE_COLUMNS - 1))
    ty = int(min(max(cy // TILE_PX, 0), TILE_ROWS - 1))
    tid = ty * TILE_COLUMNS + tx
    local_x = cx - tx * TILE_PX
    local_y = cy - ty * TILE_PX
    dist_edge = min(local_x, TILE_PX - local_x, local_y, TILE_PX - local_y)
    return tid, float(dist_edge)


def summarize_bottleneck(budget, records, quality=None):
    contingency = Counter()
    fail_tax = Counter()
    scenes = set()
    for row in records:
        selected = bool(row["tile_selected"])
        detected = bool(row["matched_final"])
        cell = f"{'selected' if selected else 'unselected'}_{'detected' if detected else 'missed'}"
        contingency[cell] += 1
        scenes.add(row["scene_id"])
        if selected and not detected:
            fail_tax[row["failure_mode"]] += 1

    selected = contingency["selected_detected"] + contingency["selected_missed"]
    unselected = contingency["unselected_detected"] + contingency["unselected_missed"]
    q = quality or {}
    return {
        "budget": budget,
        "all_ap50_95": q.get("all_ap50_95"),
        "tiny_ap50_95": q.get("tiny_ap50_95"),
        "tiny_recall": q.get("tiny_recall"),
        "tiny_fp_per_image": q.get("tiny_fp_per_image"),
        "iso_fp_tiny_recall": q.get("tiny_recall_at_tiny_fp_ref"),
        "contingency_2x2": dict(contingency),
        "gate_tile_coverage": selected / max(1, selected + unselected),
        "cond_recall_selected": contingency["selected_detected"] / max(1, selected),
        "cond_recall_unselected": contingency["unselected_detected"] / max(1, unselected),
        "selected_missed_failure_taxonomy": dict(fail_tax),
        "num_scenes": len(scenes),
    }


def load_per_gt_records(path):
    records = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gt_id = int(row["gt_id"])
            if gt_id in records:
                raise ValueError(f"duplicate GT ID {gt_id} in {path.name}")
            for field in ("tile_selected", "matched_final"):
                if row[field] not in ("0", "1"):
                    raise ValueError(f"invalid {field} for GT ID {gt_id} in {path.name}")
                row[field] = int(row[field])
            records[gt_id] = row
    if not records:
        raise ValueError(f"no per-GT records in {path.name}")
    return records


@torch.inference_mode()
def run_bottleneck_and_controls(
    ckpt_path: Path, split: str, device: torch.device, spatial_prior_order: list[int], *, reuse_per_gt: bool = False
):
    lock, digest, _, cohort = _validate_freeze()
    settings = dict(lock["settings"], half=False)
    gt, meta, reference = load_split(split, cohort, digest)
    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))

    # 1. Detailed bottleneck audit at M=5 and M=8 (learned gate) + M=5->8 marginal analysis
    per_budget_gt_records = {}
    per_budget_summary = {}
    per_gt_paths = {budget: OUT_DIR / f"per_gt_{split}_M{budget}.csv" for budget in (5, 8)}
    reused_per_gt = False
    if reuse_per_gt and all(path.is_file() for path in per_gt_paths.values()):
        try:
            cached = {budget: load_per_gt_records(path) for budget, path in per_gt_paths.items()}
            if cached[5].keys() != cached[8].keys():
                raise ValueError("M5 and M8 CSVs contain different GT IDs")
            per_budget_summary = {
                f"M{budget}": summarize_bottleneck(budget, records.values())
                for budget, records in cached.items()
            }
        except (OSError, csv.Error, KeyError, TypeError, ValueError) as exc:
            print(f"[Bottleneck] Cannot reuse per-GT CSVs ({exc}); recomputing both budgets.", flush=True)
        else:
            per_budget_gt_records = cached
            reused_per_gt = True
            print(f"[Bottleneck] Reusing {split} M5 and M8 per-GT CSVs. Prediction metrics are unavailable.", flush=True)
    elif reuse_per_gt:
        print(f"[Bottleneck] Missing {split} per-GT CSVs; recomputing both budgets.", flush=True)

    for budget in (() if reused_per_gt else per_gt_paths):
        print(f"[Bottleneck] Evaluating {split} M={budget}...", flush=True)
        model = load_ema_detector(ckpt_path, budget, device)
        grouped = defaultdict(list)
        records_out = []
        for idx, im in enumerate(gt["images"], 1):
            pixels = _decode(gt, im)
            shape = pixels.shape[:2]
            boxed, gain, pad, _ = letterbox(pixels, INPUT_SHAPE)
            gains = (round(shape[0] * gain) / shape[0], round(shape[1] * gain) / shape[1])
            tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
            out = model(tensor, return_raw=True)
            decoded = model.decode(out)  # (1, 4+nc, N_all)

            # Separate raw predictions by source (Global vs Sparse) before NMS for attribution!
            n_g = model.global_anchors.shape[0]
            raw_np = decoded[0].detach().cpu().numpy()  # (14, N_all)
            # Map raw anchor boxes to original image coordinates for candidate inspection (conf >= 0.01)
            scores_all = raw_np[4:, :]  # (10, N_all)
            max_scores = scores_all.max(axis=0)
            best_cls = scores_all.argmax(axis=0)
            cand_mask = max_scores >= 0.01
            cand_idx = np.flatnonzero(cand_mask)
            if cand_idx.size:
                cx, cy, bw, bh = raw_np[0, cand_idx], raw_np[1, cand_idx], raw_np[2, cand_idx], raw_np[3, cand_idx]
                x1 = np.clip((cx - 0.5 * bw - pad[0]) / gains[1], 0, shape[1])
                y1 = np.clip((cy - 0.5 * bh - pad[1]) / gains[0], 0, shape[0])
                x2 = np.clip((cx + 0.5 * bw - pad[0]) / gains[1], 0, shape[1])
                y2 = np.clip((cy + 0.5 * bh - pad[1]) / gains[0], 0, shape[0])
                cand_boxes = np.stack([x1, y1, x2, y2], axis=1)
                cand_scores = max_scores[cand_idx]
                cand_classes = best_cls[cand_idx]
                cand_is_sparse = cand_idx >= n_g
            else:
                cand_boxes = np.zeros((0, 4), dtype=np.float64)
                cand_scores = np.zeros((0,), dtype=np.float64)
                cand_classes = np.zeros((0,), dtype=np.int64)
                cand_is_sparse = np.zeros((0,), dtype=bool)

            # Final NMS predictions
            rows = _rows(postprocess(decoded, shape, gains, pad, settings["predict"], scorer.fusion.max_det))
            # Global-only & Sparse-only postprocessed rows for branch attribution
            g_dec = decoded[:, :, :n_g]
            s_dec = decoded[:, :, n_g:]
            g_rows = _rows(postprocess(g_dec, shape, gains, pad, settings["predict"], scorer.fusion.max_det))
            s_rows = _rows(postprocess(s_dec, shape, gains, pad, settings["predict"], scorer.fusion.max_det))

            eid = im["id"]
            excluded = scorer.excluded_boxes(eid, FrameCache(shape, {"ds": rows}, {}, {}, {}))
            grouped.update(scorer.grouped(eid, rows, excluded))

            tiny_anns = scorer.tiny.get(eid, ())
            selected_set = set(out.tile_indices[0].tolist())
            del pixels, boxed, tensor, out, decoded, g_dec, s_dec, raw_np, scores_all
            matched_final = one_to_one_match_image(tiny_anns, rows, conf_thr=0.25, iou_thr=0.5)
            matched_global = one_to_one_match_image(tiny_anns, g_rows, conf_thr=0.25, iou_thr=0.5)
            matched_sparse = one_to_one_match_image(tiny_anns, s_rows, conf_thr=0.25, iou_thr=0.5)

            sx640, sy640 = effective_scales(shape[1], shape[0], 640)
            for ann in tiny_anns:
                aid = ann["id"]
                tid, edge_d = tile_and_edge_distance(ann["bbox"], gains, pad)
                is_sel = tid in selected_set
                is_det = aid in matched_final
                # Diagnose failure mode for ALL missed targets (especially selected_missed)
                failure_mode = "detected"
                best_any_iou = 0.0
                best_same_iou = 0.0
                best_same_score = 0.0
                if not is_det:
                    ax, ay, aw, ah = ann["bbox"]
                    gbox = np.array([[ax, ay, ax + aw, ay + ah]], dtype=np.float64)
                    gcls = ann["category_id"] - 1
                    if len(cand_boxes):
                        ious = box_iou_matrix(gbox, cand_boxes)[0]
                        best_any_iou = float(ious.max())
                        same_mask = cand_classes == gcls
                        if same_mask.any():
                            best_same_iou = float(ious[same_mask].max())
                        hi_same = same_mask & (ious >= 0.5)
                        hi_any = ious >= 0.5
                        if hi_same.any():
                            best_same_score = float(cand_scores[hi_same].max())
                            if best_same_score >= 0.25:
                                failure_mode = "nms_suppressed_or_match_conflict"
                            else:
                                failure_mode = "low_score_same_cls"
                        elif hi_any.any():
                            failure_mode = "wrong_class_at_iou50"
                        elif (same_mask & (ious >= 0.1)).any():
                            if edge_d <= 12.0:
                                failure_mode = "tile_boundary_and_loc_offset"
                            else:
                                failure_mode = "localization_offset"
                        else:
                            if edge_d <= 12.0:
                                failure_mode = "tile_boundary_no_candidate"
                            else:
                                failure_mode = "no_candidate"
                    else:
                        failure_mode = "tile_boundary_no_candidate" if edge_d <= 12.0 else "no_candidate"
                records_out.append({
                    "image_id": int(eid),
                    "scene_id": im["scene_id"],
                    "gt_id": int(aid),
                    "category_id": int(ann["category_id"]),
                    "occlusion": int(ann.get("occlusion", -1)),
                    "truncation": int(ann.get("truncation", -1)),
                    "side_640": round(float(np.sqrt(ann["bbox"][2] * sx640 * ann["bbox"][3] * sy640)), 2),
                    "tile_id": int(tid),
                    "tile_selected": int(is_sel),
                    "edge_dist_px": round(edge_d, 2),
                    "matched_final": int(is_det),
                    "matched_global": int(aid in matched_global),
                    "matched_sparse": int(aid in matched_sparse),
                    "final_score": round(float(matched_final[aid][0]["confidence"]), 4) if is_det else 0.0,
                    "best_raw_any_iou": round(best_any_iou, 3),
                    "best_raw_same_iou": round(best_same_iou, 3),
                    "best_raw_same_score": round(best_same_score, 4),
                    "failure_mode": failure_mode,
                })
            if idx % 50 == 0:
                print(f"[Bottleneck] {split} M={budget} {idx}/{len(gt['images'])} images", flush=True)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        q = score_predictions(scorer, grouped, meta["reference_budget"], meta["rounded_tiny_fp_budget"])
        per_budget_summary[f"M{budget}"] = summarize_bottleneck(budget, records_out, q)
        per_budget_gt_records[budget] = {r["gt_id"]: r for r in records_out}
        # Save per-GT CSV
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        with per_gt_paths[budget].open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(records_out[0]))
            w.writeheader()
            w.writerows(records_out)
        del grouped, q, records_out

    # Marginal M=5 -> M=8 comparison!
    m5_map = per_budget_gt_records[5]
    m8_map = per_budget_gt_records[8]
    marginal = Counter()
    for gid, r5 in m5_map.items():
        r8 = m8_map[gid]
        s5, d5 = r5["tile_selected"], r5["matched_final"]
        s8, d8 = r8["tile_selected"], r8["matched_final"]
        if not s5 and s8:
            marginal["newly_selected_targets"] += 1
            if not d5 and d8:
                marginal["newly_selected_and_gained_tp"] += 1
            elif d5 and not d8:
                marginal["newly_selected_and_lost_tp"] += 1
            elif d5 and d8:
                marginal["newly_selected_already_detected_by_global"] += 1
            else:
                marginal["newly_selected_still_missed"] += 1
        elif s5 and s8:
            if not d5 and d8:
                marginal["kept_selected_gained_tp"] += 1
            elif d5 and not d8:
                marginal["kept_selected_lost_tp"] += 1
        elif s5 and not s8:
            marginal["deselected_targets"] += 1
            if d5 and not d8:
                marginal["deselected_lost_tp"] += 1
        else:
            if not d5 and d8:
                marginal["unselected_both_gained_tp"] += 1
            elif d5 and not d8:
                marginal["unselected_both_lost_tp"] += 1

    # 2. Selector strategy controls + inference disjoint ablation at M=5 (and M=6)
    selector_rows = []
    prior_t = torch.tensor(spatial_prior_order, device=device, dtype=torch.long)

    for budget in (5, 6):
        model = load_ema_detector(ckpt_path, budget, device)
        strategies = [
            ("density_rank_gate", True),
            ("density_rank_no_disjoint_infer", False),
            ("fixed_train_spatial_prior", True),
            ("random_tiles_s42", True),
            ("oracle_gt_upper_bound", True),
        ]
        for strat_name, disjoint_flag in strategies:
            print(f"[Control] {split} M={budget} strategy={strat_name}...", flush=True)
            grouped = defaultdict(list)
            sel_hits = 0
            sel_det = 0
            local_rng = np.random.default_rng(42)
            for idx, im in enumerate(gt["images"], 1):
                pixels = _decode(gt, im)
                shape = pixels.shape[:2]
                boxed, gain, pad, _ = letterbox(pixels, INPUT_SHAPE)
                gains = (round(shape[0] * gain) / shape[0], round(shape[1] * gain) / shape[1])
                tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
                eid = im["id"]
                tiny_anns = scorer.tiny.get(eid, ())

                if strat_name.startswith("density_rank"):
                    t_idx = None
                elif strat_name == "fixed_train_spatial_prior":
                    t_idx = prior_t[:budget].unsqueeze(0)
                elif strat_name == "random_tiles_s42":
                    pick = local_rng.choice(NUM_TILES, size=budget, replace=False)
                    t_idx = torch.tensor(pick, device=device, dtype=torch.long).unsqueeze(0)
                elif strat_name == "oracle_gt_upper_bound":
                    tcounts = np.zeros(NUM_TILES, dtype=np.float64)
                    for ann in tiny_anns:
                        tid, _ = tile_and_edge_distance(ann["bbox"], gains, pad)
                        tcounts[tid] += 1.0
                    # Tie-break empty tiles by train spatial prior
                    tie = np.zeros(NUM_TILES, dtype=np.float64)
                    for rank_p, tid_p in enumerate(spatial_prior_order):
                        tie[tid_p] = (NUM_TILES - rank_p) * 1e-3
                    pick = np.argsort(-(tcounts + tie))[:budget]
                    t_idx = torch.tensor(pick, device=device, dtype=torch.long).unsqueeze(0)

                out = forward_with_custom_tiles(model, tensor, t_idx, disjoint=disjoint_flag)
                decoded = model.decode(out)
                rows = _rows(postprocess(decoded, shape, gains, pad, settings["predict"], scorer.fusion.max_det))
                excluded = scorer.excluded_boxes(eid, FrameCache(shape, {"ds": rows}, {}, {}, {}))
                grouped.update(scorer.grouped(eid, rows, excluded))
                sel_set = set(out.tile_indices[0].tolist())
                del pixels, boxed, tensor, t_idx, out, decoded
                matched = one_to_one_match_image(tiny_anns, rows, conf_thr=0.25, iou_thr=0.5)
                for ann in tiny_anns:
                    tid, _ = tile_and_edge_distance(ann["bbox"], gains, pad)
                    if tid in sel_set:
                        sel_hits += 1
                        if ann["id"] in matched:
                            sel_det += 1
                del rows, excluded, matched
                if idx % 50 == 0:
                    print(f"[Control] {strat_name} {idx}/{len(gt['images'])} images", flush=True)
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
            q = score_predictions(scorer, grouped, meta["reference_budget"], meta["rounded_tiny_fp_budget"])
            elig = len(scorer.tiny_ids)
            selector_rows.append({
                "split": split,
                "budget": budget,
                "strategy": strat_name,
                "disjoint_global_p4": disjoint_flag,
                "offline_upper_bound": strat_name == "oracle_gt_upper_bound",
                "gate_coverage": sel_hits / max(1, elig),
                "cond_recall_selected": sel_det / max(1, sel_hits),
                "all_ap50_95": q["all_ap50_95"],
                "tiny_ap50_95": q["tiny_ap50_95"],
                "tiny_recall": q["tiny_recall"],
                "tiny_fp_per_image": q["tiny_fp_per_image"],
                "iso_fp_tiny_recall": q["tiny_recall_at_tiny_fp_ref"],
            })
            del grouped, q
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {
        "split": split,
        "checkpoint": str(ckpt_path.relative_to(ROOT)),
        "reused_per_gt": reused_per_gt,
        "train_pool_spatial_prior_order": spatial_prior_order,
        "bottleneck_by_budget": per_budget_summary,
        "marginal_M5_to_M8": dict(marginal),
        "selector_and_disjoint_controls": selector_rows,
    }
    (OUT_DIR / f"bottleneck_report_{split}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (OUT_DIR / f"selector_controls_{split}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(selector_rows[0]))
        w.writeheader()
        w.writerows(selector_rows)

    print(f"\n=== Bottleneck Audit Summary ({split}) ===", flush=True)
    for k, v in per_budget_summary.items():
        tiny_recall = "N/A" if v["tiny_recall"] is None else f"{v['tiny_recall']:.2%}"
        print(f"  {k}: GateCov={v['gate_tile_coverage']*100:.2f}%, CondRec(Sel)={v['cond_recall_selected']*100:.2f}%, "
              f"CondRec(Unsel)={v['cond_recall_unselected']*100:.2f}%, OverallTinyR={tiny_recall}", flush=True)
        print(f"    2x2={v['contingency_2x2']}", flush=True)
        print(f"    Selected-Missed Taxonomy={v['selected_missed_failure_taxonomy']}", flush=True)
    print(f"  Marginal M5->M8: {dict(marginal)}", flush=True)
    print("\n=== Selector & Disjoint Controls ===", flush=True)
    for r in selector_rows:
        print(f"  M={r['budget']} {r['strategy']:32s} | GateCov={r['gate_coverage']*100:5.2f}% | "
              f"CondRec={r['cond_recall_selected']*100:5.2f}% | AllAP={r['all_ap50_95']*100:5.2f} | "
              f"TinyAP={r['tiny_ap50_95']*100:5.2f} | TinyR={r['tiny_recall']*100:5.2f} | "
              f"IsoFP={r['iso_fp_tiny_recall']*100:5.2f} | TinyFP={r['tiny_fp_per_image']:5.2f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--split", choices=("official_val", "test-dev"), default="official_val")
    p.add_argument("--device", default="cuda:0")
    p.add_argument(
        "--reuse-per-gt", action="store_true",
        help="Reuse both split CSVs from the same checkpoint for per-GT diagnostics. "
             "Prediction metrics are unavailable for reused budgets; selector controls still run.",
    )
    args = p.parse_args()
    prior = compute_train_pool_spatial_prior()
    run_bottleneck_and_controls(args.ckpt, args.split, torch.device(args.device), prior, reuse_per_gt=args.reuse_per_gt)


if __name__ == "__main__":
    main()
