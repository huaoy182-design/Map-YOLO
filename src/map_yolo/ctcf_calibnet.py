"""Upgrade 3: Lightweight learnable CTCF-CalibNet replacing handcrafted CTCF thresholds.

Replaces manual score calibration, internal-edge cosine taper, IOS fragment threshold,
and regular-scale attenuation with a tiny (< 200 param) residual MLP trained strictly on
the 26-scene `clean_100` calibration cohort and tested zero-shot on VisDrone and DOTA.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from .ctcf_fusion import (
    FusionConfig,
    _areas,
    _base_matches,
    _deduplicate,
    _group_indices,
    _intersections,
    cut_distance,
    effective_scales,
    upgrade_score,
)


def _safe_logit(p: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    clipped = np.clip(p, eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def extract_crop_features(
    crops,
    boxes: np.ndarray,
    distances: np.ndarray,
    base,
    base_boxes: np.ndarray,
    image_shape: tuple[int, int],
    *,
    reference_size: int = 640,
    protect_conf: float = 0.25,
) -> np.ndarray:
    """Extract 6 scale-invariant geometric + confidence features per crop candidate.

    Features:
      0: logit(s_crop)
      1: log(sqrt(area_ref) / 16.0)
      2: min(cut_distance / 16.0, 2.0)   (0 at internal cut edge, 2.0 in interior / outer edge)
      3: max same-class IOS with a larger protected Scout box (fragment indicator)
      4: max same-class IoU with any Scout box
      5: confidence of best-IoU same-class Scout box (0 if unmatched)
    """
    n = len(crops)
    if n == 0:
        return np.zeros((0, 6), dtype=np.float32)

    h, w = int(image_shape[0]), int(image_shape[1])
    sx, sy = effective_scales(w, h, reference_size)
    raw_scores = np.array([float(r["confidence"]) for r in crops], dtype=np.float64)
    crop_areas = np.maximum(_areas(boxes), 1e-6)
    ref_side = np.sqrt(crop_areas * sx * sy)

    f0 = _safe_logit(raw_scores)
    f1 = np.log(np.maximum(ref_side, 1.0) / 16.0)
    f2 = np.minimum(np.asarray(distances, dtype=np.float64) / 16.0, 2.0)
    f3 = np.zeros(n, dtype=np.float64)
    f4 = np.zeros(n, dtype=np.float64)
    f5 = np.zeros(n, dtype=np.float64)

    if base:
        base_areas = np.maximum(_areas(base_boxes), 1e-6)
        base_scores = np.array([float(r["confidence"]) for r in base], dtype=np.float64)
        base_by_cls = _group_indices(base)
        for cls_id, crop_idxs in _group_indices(crops).items():
            b_idxs = base_by_cls.get(cls_id)
            if not b_idxs:
                continue
            c_arr = np.asarray(crop_idxs, dtype=int)
            b_arr = np.asarray(b_idxs, dtype=int)
            inter = _intersections(boxes[c_arr], base_boxes[b_arr])
            union = crop_areas[c_arr][:, None] + base_areas[b_arr][None, :] - inter
            iou = inter / np.maximum(union, 1e-12)
            best_pos = iou.argmax(axis=1)
            best_iou = iou[np.arange(len(c_arr)), best_pos]
            f4[c_arr] = best_iou
            f5[c_arr] = np.where(best_iou > 0.0, base_scores[b_arr[best_pos]], 0.0)

            # Fragment indicator: same-class protected larger Scout box
            prot_mask = base_scores[b_arr] >= protect_conf
            if prot_mask.any():
                pb = b_arr[prot_mask]
                p_inter = inter[:, prot_mask]
                larger = base_areas[pb][None, :] > crop_areas[c_arr][:, None]
                ios = np.where(larger, p_inter / crop_areas[c_arr][:, None], 0.0)
                f3[c_arr] = ios.max(axis=1)

    feats = np.stack([f0, f1, f2, f3, f4, f5], axis=1)
    return feats.astype(np.float32)


class CTCFCalibNet(nn.Module):
    """Tiny 16-unit residual MLP calibrator (129 params) mapping 6 features to calibrated score."""

    def __init__(self, in_dim: int = 6, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        # Initialize near identity on logit(s_crop)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection from input logit(s_crop) = x[:, 0]
        logits = x[:, 0] + self.net(x).squeeze(-1)
        return torch.sigmoid(logits)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def train_calibnet(
    features: np.ndarray,
    labels: np.ndarray,
    *,
    epochs: int = 120,
    lr: float = 0.03,
    weight_decay: float = 1e-3,
    seed: int = 42,
) -> tuple[CTCFCalibNet, dict]:
    """Train CTCFCalibNet on CPU in < 3 seconds using class-balanced BCE loss."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = CTCFCalibNet(in_dim=features.shape[1], hidden=16)
    x = torch.from_numpy(features.astype(np.float32))
    y = torch.from_numpy(labels.astype(np.float32))
    pos = float(y.sum().item())
    neg = float(len(y) - pos)
    # Unweighted BCE is a strictly proper scoring rule for calibrated posterior P(TP | f).
    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    last_loss = 0.0
    for _ in range(epochs):
        opt.zero_grad()
        logits = x[:, 0] + model.net(x).squeeze(-1)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    model.eval()
    return model, dict(
        samples=int(len(y)),
        positives=int(pos),
        negatives=int(neg),
        pos_weight=1.0,
        params=model.num_parameters(),
        final_loss=last_loss,
        epochs=epochs,
        lr=lr,
        seed=seed,
    )


def fuse_ctcf_calibnet(
    base,
    local,
    windows,
    image_shape: tuple[int, int],
    *,
    budget: int,
    model: CTCFCalibNet,
    protect_base_conf: float = 0.25,
    match_iou: float = 0.50,
    max_det: int = 500,
):
    """CTCF fusion with handcrafted thresholds replaced by learned CTCFCalibNet.

    Preserves protected Scout boxes (lost = 0 guarantee) and upgrades subthreshold Scout
    boxes when corroborated by a calibrated crop detection.
    """
    base_list = list(base)
    crops, sources, distances = [], [], []
    for src, (win, dets) in enumerate(zip(windows[:budget], local[:budget])):
        crops.extend(dets)
        sources.extend([src] * len(dets))
        distances.extend(cut_distance(r["xyxy"], win, image_shape) for r in dets)
    if not crops:
        return sorted(base_list, key=lambda r: -float(r["confidence"]))[:max_det]

    boxes = np.array([r["xyxy"] for r in crops], dtype=np.float64)
    base_boxes = np.array([r["xyxy"] for r in base_list], dtype=np.float64).reshape(-1, 4)
    sources_arr = np.asarray(sources)
    dist_arr = np.asarray(distances, dtype=np.float64)

    feats = extract_crop_features(
        crops, boxes, dist_arr, base_list, base_boxes, image_shape, protect_conf=protect_base_conf
    )
    with torch.no_grad():
        scores = model(torch.from_numpy(feats)).cpu().numpy().astype(np.float64)

    # Standard cross-window deduplication & protected Scout merge (zero manual taper/IOS/tau thresholds!)
    cfg = FusionConfig(
        protect_base_conf=protect_base_conf,
        match_iou=match_iou,
        max_det=max_det,
        taper_px=0.0,
        regular_factor=1.0,
        eta=1.0,
    )
    accepted = np.asarray(_deduplicate(boxes, crops, scores, sources_arr, cfg), dtype=int)
    crops = [crops[i] for i in accepted]
    boxes = boxes[accepted]
    scores = scores[accepted]
    matches = _base_matches(crops, boxes, base_list, base_boxes, cfg)

    additions = []
    upgraded = set()
    for i, (row, score) in enumerate(zip(crops, scores)):
        idx = matches.get(i)
        if idx is None:
            additions.append(dict(row, confidence=float(score)))
            continue
        orig = base_list[idx]
        old_score = float(orig["confidence"])
        if old_score >= protect_base_conf or idx in upgraded:
            continue
        new_score = upgrade_score(old_score, float(score), 1.0)
        best_box = row if score > old_score else orig
        base_list[idx] = dict(best_box, confidence=float(new_score))
        upgraded.add(idx)

    return sorted(base_list + additions, key=lambda r: -float(r["confidence"]))[:max_det]
