"""Section 5.2 Paired Scene-Level Bootstrap (B=2,000) for AP and P90 Latency Differences.

Strictly enforces:
1. Scene-level cluster resampling WITH replacement, preserving repeated-scene weights
   (NOT deduplicating resampled scenes!) and recomputing pooled AP on each bootstrap draw.
2. Paired P90 latency difference: P90(A_b) - P90(B_b) computed on paired image/scene
   resamples, NEVER P90(A_i - B_i).
"""

from __future__ import annotations

import numpy as np


def paired_p90_bootstrap(
    times_a: np.ndarray,
    times_b: np.ndarray,
    group_ids: list[str] | None = None,
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Estimate P90(A) - P90(B) and Median(A) - Median(B) with 95% paired cluster bootstrap CI."""
    a = np.asarray(times_a, dtype=np.float64)
    b = np.asarray(times_b, dtype=np.float64)
    assert len(a) == len(b) and len(a) > 0
    if group_ids is None:
        groups = [np.array([i], dtype=np.int64) for i in range(len(a))]
    else:
        assert len(group_ids) == len(a)
        uniq = sorted(set(group_ids))
        gmap = {g: [] for g in uniq}
        for i, g in enumerate(group_ids):
            gmap[g].append(i)
        groups = [np.asarray(gmap[g], dtype=np.int64) for g in uniq]

    rng = np.random.default_rng(seed)
    n_g = len(groups)
    obs_p90_a, obs_p90_b = float(np.percentile(a, 90)), float(np.percentile(b, 90))
    obs_med_a, obs_med_b = float(np.median(a)), float(np.median(b))
    obs_dp90 = obs_p90_a - obs_p90_b
    obs_dmed = obs_med_a - obs_med_b

    dp90_draws = np.empty(n_resamples, dtype=np.float64)
    dmed_draws = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        pick = rng.integers(0, n_g, size=n_g)
        idx = np.concatenate([groups[g] for g in pick])
        dp90_draws[k] = np.percentile(a[idx], 90) - np.percentile(b[idx], 90)
        dmed_draws[k] = np.median(a[idx]) - np.median(b[idx])

    p90_lo, p90_hi = np.percentile(dp90_draws, [2.5, 97.5]).tolist()
    med_lo, med_hi = np.percentile(dmed_draws, [2.5, 97.5]).tolist()
    p_two_p90 = float(2.0 * min(np.mean(dp90_draws <= 0.0), np.mean(dp90_draws >= 0.0)))
    return {
        "n_samples": int(len(a)),
        "n_groups": int(n_g),
        "n_resamples": int(n_resamples),
        "p90_a_ms": obs_p90_a,
        "p90_b_ms": obs_p90_b,
        "delta_p90_ms": obs_dp90,
        "delta_p90_ci95": [float(p90_lo), float(p90_hi)],
        "delta_p90_p_two_sided": min(1.0, p_two_p90),
        "median_a_ms": obs_med_a,
        "median_b_ms": obs_med_b,
        "delta_median_ms": obs_dmed,
        "delta_median_ci95": [float(med_lo), float(med_hi)],
    }


def _weighted_ap101(scores: np.ndarray, is_tp: np.ndarray, weights: np.ndarray, total_gt_weight: float) -> float:
    """Exact 101-point COCO AP with non-negative integer repeat weights per detection."""
    if total_gt_weight <= 0 or len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp_w = np.cumsum(is_tp[order] * weights[order])
    tot_w = np.cumsum(weights[order])
    recall = tp_w / total_gt_weight
    precision = tp_w / np.maximum(tot_w, 1e-12)
    env = np.maximum.accumulate(precision[::-1])[::-1]
    r_pts = np.linspace(0.0, 1.0, 101)
    idx = np.searchsorted(recall, r_pts, side="left")
    return float(np.append(env, 0.0)[idx].mean())


def paired_scene_ap_bootstrap(
    scene_eval_a: dict[str, dict],
    scene_eval_b: dict[str, dict],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
) -> dict:
    """Exact weighted scene-level paired bootstrap for multi-class/single-class AP50:95.

    Each scene_eval[scene_id] maps (class_id, iou_idx) -> {
        "gt": int,
        "scores": np.ndarray (float64),
        "tp": np.ndarray (uint8 / bool),
    }.
    Repeatedly resamples scenes with replacement, accumulating exact integer multiplicities
    (preserving duplicate scene weights!) and recomputing pooled AP50:95 on every draw.
    """
    scenes = sorted(scene_eval_a.keys())
    assert scenes == sorted(scene_eval_b.keys())
    n_s = len(scenes)
    keys = sorted({k for s in scenes for k in scene_eval_a[s].keys()} | {k for s in scenes for k in scene_eval_b[s].keys()})

    # Pre-pack arrays per key across scenes for fast draw computation
    packed_a, packed_b = {}, {}
    for key in keys:
        for src, dst in ((scene_eval_a, packed_a), (scene_eval_b, packed_b)):
            gts = np.array([src[s].get(key, {}).get("gt", 0) for s in scenes], dtype=np.float64)
            sc_list, tp_list, sidx_list = [], [], []
            for si, s in enumerate(scenes):
                entry = src[s].get(key)
                if entry and len(entry["scores"]):
                    sc_list.append(entry["scores"])
                    tp_list.append(entry["tp"])
                    sidx_list.append(np.full(len(entry["scores"]), si, dtype=np.int32))
            if sc_list:
                sc = np.concatenate(sc_list)
                tp = np.concatenate(tp_list)
                si_arr = np.concatenate(sidx_list)
                ord_idx = np.argsort(-sc, kind="stable")
                tp_positions = np.flatnonzero(tp[ord_idx])
                # Precision can reach a new envelope maximum only at a TP.
                # Drop the FP tail after the final possible TP before resampling.
                stop = int(tp_positions[-1]) + 1 if tp_positions.size else 0
                dst[key] = (gts, si_arr[ord_idx[:stop]], tp_positions)
            else:
                dst[key] = (gts, np.empty(0, dtype=np.int32), np.empty(0, dtype=np.intp))

    r_pts = np.linspace(0.0, 1.0, 101)

    def eval_weights(packed, mult: np.ndarray) -> float:
        aps = []
        for key in keys:
            gts, si_arr, tp_positions = packed[key]
            tot_gt = float(np.dot(gts, mult))
            if tot_gt <= 0:
                continue
            if tp_positions.size == 0:
                aps.append(0.0)
                continue
            w = mult[si_arr]
            tp_weights = w[tp_positions]
            active_tp = tp_weights > 0
            if not active_tp.any():
                aps.append(0.0)
                continue
            tp_c = np.cumsum(tp_weights[active_tp])
            tot_c = np.cumsum(w)[tp_positions[active_tp]]
            rec = tp_c / tot_gt
            prec = tp_c / tot_c
            env = np.maximum.accumulate(prec[::-1])[::-1]
            idx = np.searchsorted(rec, r_pts, side="left")
            aps.append(float(np.append(env, 0.0)[idx].mean()))
        return float(np.mean(aps)) if aps else 0.0

    ones = np.ones(n_s, dtype=np.float64)
    obs_a = eval_weights(packed_a, ones)
    obs_b = eval_weights(packed_b, ones)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for k in range(n_resamples):
        draw = rng.integers(0, n_s, size=n_s)
        mult = np.bincount(draw, minlength=n_s).astype(np.float64)
        diffs[k] = eval_weights(packed_a, mult) - eval_weights(packed_b, mult)

    lo, hi = np.percentile(diffs, [2.5, 97.5]).tolist()
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "n_scenes": int(n_s),
        "n_resamples": int(n_resamples),
        "ap_a": obs_a,
        "ap_b": obs_b,
        "delta_ap": obs_a - obs_b,
        "delta_ap_pp": 100.0 * (obs_a - obs_b),
        "ci95_pp": [100.0 * float(lo), 100.0 * float(hi)],
        "p_two_sided": min(1.0, p_two),
    }
