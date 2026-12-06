"""Priority 2: Soft interior-gated CTCF-Refine v2 for zero/low-loss localization refinement."""

from __future__ import annotations

from dataclasses import dataclass
from math import inf, isfinite

import numpy as np

from .ctcf_fusion import (
    FusionConfig,
    _areas,
    _group_indices,
    _intersections,
    _without_base_fragments,
    border_taper,
    calibrate_scores,
    cut_distance,
    effective_scales,
    fuse_ctcf,
)


@dataclass(frozen=True)
class SoftRefineConfig:
    """Parameters for interior-gated convex coordinate refinement of protected Scout boxes."""

    alpha: float = 0.5
    refine_iou: float = 0.75
    refine_conf_margin: float = 0.0
    min_cut_px: float = 12.0
    confidence_weighted: bool = False

    def __post_init__(self):
        if not isfinite(self.alpha) or not 0.0 <= self.alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not isfinite(self.refine_iou) or not 0.0 <= self.refine_iou <= 1.0:
            raise ValueError("refine_iou must be in [0, 1]")
        if not isfinite(self.refine_conf_margin):
            raise ValueError("refine_conf_margin must be finite")
        if not isfinite(self.min_cut_px) or self.min_cut_px < 0.0:
            raise ValueError("min_cut_px must be finite and nonnegative")


def _soft_refinements(crops, boxes, scores, distances, base, base_boxes, config, soft_cfg):
    """Find best interior-gated crop box per protected Scout box and blend coordinates."""
    if soft_cfg.alpha == 0.0 or not crops or not base:
        return {}
    crop_classes = _group_indices(crops)
    dist_arr = np.asarray(distances, dtype=float)
    result = {}
    for category, group in _group_indices(base).items():
        indices = [i for i in group if base[i]["confidence"] >= config.protect_base_conf]
        candidates = crop_classes.get(category)
        if not indices or not candidates:
            continue
        cand_scores = scores[candidates]
        cand_dist = dist_arr[candidates]
        scout_boxes, crop_boxes = base_boxes[indices], boxes[candidates]
        inter = _intersections(scout_boxes, crop_boxes)
        union = _areas(scout_boxes)[:, None] + _areas(crop_boxes) - inter
        iou = inter / np.maximum(union, 1e-12)
        min_score = np.array([base[i]["confidence"] for i in indices]) + soft_cfg.refine_conf_margin
        interior = cand_dist >= soft_cfg.min_cut_px
        eligible = (iou >= soft_cfg.refine_iou) & (cand_scores >= min_score[:, None]) & interior[None, :]
        best_scores = np.where(eligible, cand_scores, -inf).max(axis=1)
        ties = eligible & (cand_scores == best_scores[:, None])
        best = np.where(ties, iou, -1.0).argmax(axis=1)
        for pos in np.flatnonzero(eligible.any(axis=1)):
            scout_idx = indices[pos]
            crop_idx = candidates[best[pos]]
            s_scout = float(base[scout_idx]["confidence"])
            s_crop = float(cand_scores[best[pos]])
            w_alpha = (
                soft_cfg.alpha * (s_crop / max(s_scout + s_crop, 1e-12))
                if soft_cfg.confidence_weighted
                else soft_cfg.alpha
            )
            b_scout = base_boxes[scout_idx]
            b_crop = boxes[crop_idx]
            blended = (1.0 - w_alpha) * b_scout + w_alpha * b_crop
            result[scout_idx] = [float(v) for v in blended]
    return result


def fuse_ctcf_refine_v2(base, local, windows, image_shape, *, budget, config=FusionConfig(),
                        soft_cfg=SoftRefineConfig()):
    """Apply standard CTCF fusion, then soft-blend coordinates of eligible protected Scout boxes.

    Preserves all scores, ordering, detection count, and non-protected merge decisions
    identically to baseline CTCF.
    """
    if config.refine_iou is not None:
        raise ValueError("Pass an unrefined FusionConfig to fuse_ctcf_refine_v2")
    fused = fuse_ctcf(base, local, windows, image_shape, budget=budget, config=config)
    if soft_cfg.alpha == 0.0 or not base or not local or budget <= 0:
        return fused

    base_list = list(base)
    crops, distances = [], []
    use_edges = config.taper_px > 0
    for window, detections in zip(windows[:budget], local[:budget]):
        crops.extend(detections)
        distances.extend(cut_distance(row["xyxy"], window, image_shape) for row in detections)
    if not crops:
        return fused

    boxes = np.array([r["xyxy"] for r in crops], dtype=float)
    base_boxes = np.array([r["xyxy"] for r in base_list], dtype=float).reshape(-1, 4)
    scores = np.array([r["confidence"] for r in crops], dtype=float)
    if config.tau_by_budget is not None:
        scores = calibrate_scores(scores, config.tau_by_budget[budget], config.temperature, config.match_conf)
    if use_edges:
        scores *= [border_taper(d, config.taper_px, config.taper_floor) for d in distances]
    keep = _without_base_fragments(boxes, crops, base_boxes, base_list, config)
    if config.regular_factor < 1:
        h, w = image_shape
        sx, sy = effective_scales(w, h, config.reference_size)
        regular = _areas(boxes) * sx * sy >= config.regular_px ** 2
        if config.regular_edge_only and use_edges:
            regular &= np.asarray(distances) < config.taper_px
        elif config.regular_edge_only:
            regular[:] = False
        if config.regular_factor == 0:
            keep &= ~regular
        else:
            scores[regular] *= config.regular_factor

    crops = [row for row, ok in zip(crops, keep) if ok]
    boxes = boxes[keep]
    scores = scores[keep]
    distances = [d for d, ok in zip(distances, keep) if ok]
    refinements = _soft_refinements(crops, boxes, scores, distances, base_list, base_boxes, config, soft_cfg)
    if not refinements:
        return fused

    # Protected Scout boxes pass through fuse_ctcf verbatim (same category, confidence, xyxy).
    # Map each refined protected Scout entry by exact key (category_id, confidence, tuple(xyxy)).
    pending = {}
    for idx, new_xyxy in refinements.items():
        row = base_list[idx]
        key = (row["class_id"], float(row["confidence"]), tuple(float(v) for v in row["xyxy"]))
        pending.setdefault(key, []).append(new_xyxy)

    updated = []
    for row in fused:
        key = (row["class_id"], float(row["confidence"]), tuple(float(v) for v in row["xyxy"]))
        queue = pending.get(key)
        if queue:
            updated.append(dict(row, xyxy=queue.pop(0)))
        else:
            updated.append(row)
    return updated
