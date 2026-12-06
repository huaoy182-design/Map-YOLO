"""Priority 3: Active-Vision dynamic canvas budget allocation (K in {0, 4, 8})."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np

from .semantic_prior import _box_occupancy, _score_map


@dataclass(frozen=True)
class DynamicBudgetPolicy:
    """Threshold policy mapping P3 canvas marginal utilities (g1, g2) to K in {0, 4, 8}."""

    tau_c1: float
    tau_c2: float
    lam: float = 0.0

    def __post_init__(self):
        if not isfinite(self.tau_c1) or not isfinite(self.tau_c2):
            raise ValueError("Thresholds must be finite")
        if self.tau_c1 < 0.0 or self.tau_c2 < 0.0:
            raise ValueError("Thresholds must be nonnegative")

    def decide(self, g1: float, g2: float) -> int:
        """Select discrete CUDA-Graph-compatible canvas budget K in {0, 4, 8}."""
        if g1 < self.tau_c1:
            return 0
        if g2 < self.tau_c2:
            return 4
        return 8


def unnormalized_p3_marginal_gains(
    p_obj,
    windows,
    image_shape,
    *,
    reliable_boxes=None,
    gamma: float = 0.5,
    mask_suppress: float = 0.5,
    shrink: float = 0.1,
    decay_factor: float = 0.05,
):
    """Compute per-window unnormalized P3 submodular marginal gains without peak division.

    Peak normalization in `build_prior` is scale-invariant for window ranking, but erases
    scene-level objectness intensity needed to distinguish empty scenes (K=0) from crowded
    scenes (K=4 or K=8). Here we evaluate the same submodular decay on the unnormalized
    objectness field and normalize by grid cell count so thresholds generalize across aspect ratios.
    """
    score = np.power(_score_map(p_obj), gamma).astype(np.float64)
    if mask_suppress and reliable_boxes is not None:
        occupancy = _box_occupancy(reliable_boxes, image_shape, score.shape, shrink)
        score *= 1.0 - mask_suppress * occupancy.clip(0.0, 1.0)
    h, w = int(image_shape[0]), int(image_shape[1])
    rh, rw = score.shape
    cx = (np.arange(rw) + 0.5) * w / rw
    cy = (np.arange(rh) + 0.5) * h / rh
    remaining = score.copy()
    gains = []
    norm = float(rh * rw)
    for x1, y1, x2, y2 in windows:
        x_lo, x_hi = int(cx.searchsorted(x1)), int(cx.searchsorted(x2))
        y_lo, y_hi = int(cy.searchsorted(y1)), int(cy.searchsorted(y2))
        patch = remaining[y_lo:y_hi, x_lo:x_hi]
        gains.append(float(patch.sum()) / norm)
        remaining[y_lo:y_hi, x_lo:x_hi] *= decay_factor
    return gains


def canvas_utilities(gains):
    """Aggregate per-window marginal gains into Canvas-1 (W1..W4) and Canvas-2 (W5..W8) utilities."""
    g1 = float(sum(gains[:4]))
    g2 = float(sum(gains[4:8]))
    return g1, g2


def calibrate_dynamic_policy(
    records,
    *,
    lam: float,
    gflops_by_k=(1.91073024, 14.37534144, 26.83995264),
    n_grid: int = 25,
):
    """Calibrate (tau_c1, tau_c2) on clean_100 to maximize E[U_detection - lambda * C_compute].

    Each record is a dict with keys:
      - g1, g2: canvas marginal utilities from `canvas_utilities`
      - tp0, tp4, tp8: matched tiny true positives at K in {0, 4, 8}
      - fp0, fp4, fp8: tiny false positives at K in {0, 4, 8} (optional, informational)
      - gt_tiny: number of eligible tiny GT boxes in the image

    Utility per image is normalized tiny recovery U_i(K) = tp(K) / mean_gt_tiny, and compute
    cost is normalized canvases C_i(K) = gflops(K) / gflops(4).
    """
    if not records:
        raise ValueError("Calibration records must be nonempty")
    total_gt = sum(float(r["gt_tiny"]) for r in records)
    if total_gt <= 0:
        raise ValueError("Calibration set must contain tiny ground-truth targets")
    g1_vals = np.array([r["g1"] for r in records], dtype=float)
    g2_vals = np.array([r["g2"] for r in records], dtype=float)
    tp = {k: np.array([r[f"tp{k}"] for r in records], dtype=float) for k in (0, 4, 8)}
    cost = {0: gflops_by_k[0] / gflops_by_k[1], 4: 1.0, 8: gflops_by_k[2] / gflops_by_k[1]}

    q = np.linspace(0.0, 1.0, n_grid)
    c1_grid = np.unique(np.concatenate(([0.0], np.quantile(g1_vals, q), [float(g1_vals.max()) + 1e-6])))
    c2_grid = np.unique(np.concatenate(([0.0], np.quantile(g2_vals, q), [float(g2_vals.max()) + 1e-6])))

    best_obj = -np.inf
    best_policy = None
    best_stats = None
    n = float(len(records))
    for t1 in c1_grid:
        use_c1 = g1_vals >= t1
        for t2 in c2_grid:
            use_c2 = use_c1 & (g2_vals >= t2)
            k_choice = np.where(use_c2, 8, np.where(use_c1, 4, 0))
            matched = np.where(k_choice == 8, tp[8], np.where(k_choice == 4, tp[4], tp[0])).sum()
            mean_cost = np.where(k_choice == 8, cost[8], np.where(k_choice == 4, cost[4], cost[0])).mean()
            recall = matched / total_gt
            obj = float(recall - lam * mean_cost)
            if obj > best_obj + 1e-12:
                best_obj = obj
                best_policy = DynamicBudgetPolicy(tau_c1=float(t1), tau_c2=float(t2), lam=float(lam))
                best_stats = dict(
                    objective=obj,
                    tiny_recall=float(recall),
                    mean_k=float(k_choice.mean()),
                    mean_gflops=float(mean_cost * gflops_by_k[1]),
                    frac_k0=float((k_choice == 0).mean()),
                    frac_k4=float((k_choice == 4).mean()),
                    frac_k8=float((k_choice == 8).mean()),
                    images=int(n),
                )
    return best_policy, best_stats
