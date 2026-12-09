"""DS Section 3.4 Exploratory Pilot: Counterfactual Marginal-Gain Utility Gate vs Density-Rank.

Measures exact per-tile marginal tiny-TP gain Delta_TP(t) when activating single tile t
relative to Global-only predictions on clean_100 (100 train-side images) and official_val (548 images),
then tests:
1. Correlation between true counterfactual Delta_TP(t) and (a) GT tiny count, (b) learned DS-Rank gate logits.
2. Offline counterfactual marginal-utility oracle vs GT-density oracle vs DS-Rank at M=5 on official_val.
3. Lightweight MLP utility probe fitted on clean_100 Global-P4 tile features and evaluated on official_val.

Honest exploratory pilot: reports exact numbers whether positive or negative!
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "revision/shared/scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmark_controlled_fusion_and_testdev import _decode
from diagnose_ds_bottleneck import forward_with_custom_tiles, one_to_one_match_image, tile_and_edge_distance
from eval_route1_ctcf_confirm_and_6k8k import load_clean
from eval_route3_dual_scale import load_ema_detector
from eval_route3_fovea_p2 import postprocess, score_predictions
from load_px_ds_official_val import load_official_val
from map_yolo.dual_scale_sparse import GLOBAL_SHAPE, INPUT_SHAPE, NUM_TILES
from map_yolo.fovea_p2_train import letterbox
from run_route_b_final_benchmark import FinalQuality, FrameCache, _fusion_config, _rows, _validate_freeze

OUT_DIR = ROOT / "revision/DS/results/marginal_gain_pilot"
DEFAULT_CKPT = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/last.pt"


def load_pilot_splits(settings, cohort):
    fit_gt, _, _ = load_clean(settings, cohort)
    eval_gt = load_official_val(cohort)
    fit_scenes = {image["scene_id"] for image in fit_gt["images"]}
    eval_scenes = {image["scene_id"] for image in eval_gt["images"]}
    if fit_scenes != set(cohort["scene_ids"]["clean_100"]) or fit_scenes & eval_scenes:
        raise ValueError("Expected frozen clean_100 scenes disjoint from official_val")
    return fit_gt, eval_gt


@torch.inference_mode()
def extract_counterfactual_tile_utilities(model, gt: dict, settings: dict, device: torch.device):
    """For every image and every tile t in 0..14, compute Global P4 pooled feature + counterfactual Delta_TP(t)."""
    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))
    pred_cfg = settings["predict"]
    rows_out = []
    feats_list = []
    utils_list = []
    counts_list = []
    logits_list = []

    for idx, im in enumerate(gt["images"], 1):
        pixels = _decode(gt, im)
        shape = pixels.shape[:2]
        boxed, gain, pad, _ = letterbox(pixels, INPUT_SHAPE)
        gains = (round(shape[0] * gain) / shape[0], round(shape[1] * gain) / shape[1])
        tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
        eid = im["id"]
        tiny_anns = scorer.tiny.get(eid, ())

        # Global-only pass & P4 feature pooling per 3x5 tile
        g_img = F.interpolate(tensor, size=GLOBAL_SHAPE, mode="bilinear", align_corners=False)
        g_outs = model._run_layers(g_img, 23)
        head = model.model[-1]
        g_feats = [g_outs[i] for i in head.f]
        p4_feat = g_feats[0]  # (1, C, 48, 80)
        # Pool (48, 80) -> (3, 5) via 16x16 avg + max concat
        tile_avg = F.avg_pool2d(p4_feat, 16).flatten(2).transpose(1, 2)[0]  # (15, C)
        tile_max = F.max_pool2d(p4_feat, 16).flatten(2).transpose(1, 2)[0]  # (15, C)
        tile_feat = torch.cat([tile_avg, tile_max], dim=-1).cpu().numpy()   # (15, 2C)
        gate_logits = model.gate(p4_feat)[0].cpu().numpy()                  # (15,)

        # Global-only baseline matches (no sparse tiles)
        g_raw = head.forward_head(g_feats, **head.one2many)
        from ultralytics.utils.tal import dist2bbox
        g_boxes = dist2bbox(g_raw["boxes"], model.global_anchors.T, xywh=True, dim=1) * model.global_strides.T
        g_dec = torch.cat((g_boxes, g_raw["scores"].sigmoid()), dim=1)
        g_rows = _rows(postprocess(g_dec, shape, gains, pad, pred_cfg, scorer.fusion.max_det))
        base_tp = len(one_to_one_match_image(tiny_anns, g_rows, conf_thr=0.25, iou_thr=0.5))
        del g_img, g_outs, g_feats, p4_feat, tile_avg, tile_max, g_raw, g_boxes, g_dec

        # Per-tile GT tiny counts
        tcounts = np.zeros(NUM_TILES, dtype=np.float32)
        for ann in tiny_anns:
            tid, _ = tile_and_edge_distance(ann["bbox"], gains, pad)
            tcounts[tid] += 1.0

        # Counterfactual single-tile marginal gain Delta_TP(t) for each t in 0..14
        # Evaluate tile t using budget=4 filled with [t, t, t, t]? NO — duplicate tiles would duplicate sparse anchors!
        # Instead run sparse on [t] directly (batch=1, M=1) via model._sparse_predictions!
        delta_tp = np.zeros(NUM_TILES, dtype=np.float32)
        for t in range(NUM_TILES):
            t_idx = torch.tensor([[t]], device=device, dtype=torch.long)
            out_t = forward_with_custom_tiles(model, tensor, t_idx, disjoint=True)
            dec_t = model.decode(out_t)
            rows_t = _rows(postprocess(dec_t, shape, gains, pad, pred_cfg, scorer.fusion.max_det))
            tp_t = len(one_to_one_match_image(tiny_anns, rows_t, conf_thr=0.25, iou_thr=0.5))
            delta_tp[t] = float(tp_t - base_tp)
            del t_idx, out_t, dec_t, rows_t
        del pixels, boxed, tensor

        feats_list.append(tile_feat)
        utils_list.append(delta_tp)
        counts_list.append(tcounts)
        logits_list.append(gate_logits)
        rows_out.append({
            "image_id": int(eid),
            "base_tiny_tp": int(base_tp),
            "total_tiny_gt": len(tiny_anns),
            "sum_delta_tp": float(delta_tp.sum()),
            "pos_tiles": int((delta_tp > 0).sum()),
            "neg_tiles": int((delta_tp < 0).sum()),
        })
        if idx % 25 == 0 or idx == len(gt["images"]):
            print(f"  Counterfactual tiles {idx}/{len(gt['images'])}", flush=True)

    return (
        np.stack(feats_list, axis=0),   # (N, 15, 2C)
        np.stack(utils_list, axis=0),   # (N, 15)
        np.stack(counts_list, axis=0),  # (N, 15)
        np.stack(logits_list, axis=0),  # (N, 15)
        rows_out,
    )


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    x = np.asarray(a, dtype=np.float64).ravel()
    y = np.asarray(b, dtype=np.float64).ravel()
    if x.size < 2:
        return 0.0
    def _rank(v: np.ndarray) -> np.ndarray:
        order = np.argsort(v, kind="mergesort")
        s = v[order]
        ranks = np.empty_like(s, dtype=np.float64)
        n = s.size
        i = 0
        while i < n:
            j = i + 1
            while j < n and s[j] == s[i]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1)
            i = j
        return ranks
    rx, ry = _rank(x), _rank(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    val = float(np.dot(rx, ry) / denom) if denom > 0.0 else 0.0
    return val if np.isfinite(val) else 0.0


def train_utility_probe(x_train: np.ndarray, y_train: np.ndarray, epochs: int = 400, lr: float = 1e-3, wd: float = 1e-2):
    """Train a lightweight L2-regularized MLP with ListNet ranking loss on counterfactual Delta_TP(t)."""
    torch.manual_seed(42)
    N, T, D = x_train.shape
    mu = x_train.mean(axis=(0, 1), keepdims=True)
    sd = x_train.std(axis=(0, 1), keepdims=True) + 1e-6
    xn = torch.tensor((x_train - mu) / sd, dtype=torch.float32)
    yn = torch.tensor(np.clip(y_train, 0.0, None), dtype=torch.float32)

    net = nn.Sequential(nn.Linear(D, 32), nn.ReLU(), nn.Dropout(0.2), nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        pred = net(xn).squeeze(-1)  # (N, 15)
        # ListNet cross-entropy on images with >0 marginal utility + Huber regression
        pos_img = yn.sum(dim=1) > 0
        reg_loss = F.smooth_l1_loss(pred, torch.tensor(y_train, dtype=torch.float32))
        if pos_img.any():
            p_tgt = yn[pos_img] / yn[pos_img].sum(dim=1, keepdim=True)
            rank_loss = -(p_tgt * F.log_softmax(pred[pos_img], dim=1)).sum(dim=1).mean()
        else:
            rank_loss = pred.sum() * 0.0
        loss = rank_loss + 0.25 * reg_loss
        loss.backward()
        opt.step()
    net.eval()
    return net, mu, sd


@torch.inference_mode()
def eval_strategy(model, gt, settings, device, tile_scores_per_img: np.ndarray, budget: int):
    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))
    grouped = defaultdict(list)
    ref = {"tiny_fp_per_image": 10.0, "all_fp_per_image": 20.0}
    for idx, im in enumerate(gt["images"]):
        pixels = _decode(gt, im)
        shape = pixels.shape[:2]
        boxed, gain, pad, _ = letterbox(pixels, INPUT_SHAPE)
        gains = (round(shape[0] * gain) / shape[0], round(shape[1] * gain) / shape[1])
        tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
        pick = np.argsort(-tile_scores_per_img[idx])[:budget]
        t_idx = torch.tensor(pick, device=device, dtype=torch.long).unsqueeze(0)
        out = forward_with_custom_tiles(model, tensor, t_idx, disjoint=True)
        rows = _rows(postprocess(model.decode(out), shape, gains, pad, settings["predict"], scorer.fusion.max_det))
        del pixels, boxed, tensor, t_idx, out
        eid = im["id"]
        excluded = scorer.excluded_boxes(eid, FrameCache(shape, {"ds": rows}, {}, {}, {}))
        grouped.update(scorer.grouped(eid, rows, excluded))
    return score_predictions(scorer, grouped, ref, 10.0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    p.add_argument("--budget", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    lock, _, _, cohort_meta = _validate_freeze()
    settings = dict(lock["settings"], half=False)

    fit_gt, eval_gt = load_pilot_splits(lock["settings"], cohort_meta)
    model = load_ema_detector(args.ckpt, args.budget, device)

    print("=== 1. Extracting Counterfactual Tile Utilities on clean_100 ===", flush=True)
    x_tr, y_tr, _, _, _ = extract_counterfactual_tile_utilities(model, fit_gt, settings, device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("=== 2. Fitting Lightweight Utility Probe on clean_100 ===", flush=True)
    probe, mu, sd = train_utility_probe(x_tr, y_tr)

    print("=== 3. Extracting Counterfactual Tile Utilities on official_val ===", flush=True)
    x_te, y_te, c_te, l_te, _ = extract_counterfactual_tile_utilities(model, eval_gt, settings, device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    with torch.no_grad():
        pred_te = probe(torch.tensor((x_te - mu) / sd, dtype=torch.float32)).squeeze(-1).numpy()

    # Correlations on official_val
    corr_summary = {
        "spearman_deltaTP_vs_gt_tiny_count": spearman_corr(y_te, c_te),
        "spearman_deltaTP_vs_ds_rank_logits": spearman_corr(y_te, l_te),
        "spearman_deltaTP_vs_utility_probe": spearman_corr(y_te, pred_te),
        "fraction_tiles_pos_delta_tp": float((y_te > 0).mean()),
        "fraction_tiles_zero_delta_tp": float((y_te == 0).mean()),
        "fraction_tiles_neg_delta_tp": float((y_te < 0).mean()),
        "mean_delta_tp_top5_ds_rank": float(np.mean([y_te[i, np.argsort(-l_te[i])[:5]].sum() for i in range(len(y_te))])),
        "mean_delta_tp_top5_probe": float(np.mean([y_te[i, np.argsort(-pred_te[i])[:5]].sum() for i in range(len(y_te))])),
        "mean_delta_tp_top5_gt_count_oracle": float(np.mean([y_te[i, np.argsort(-c_te[i])[:5]].sum() for i in range(len(y_te))])),
        "mean_delta_tp_top5_delta_tp_oracle": float(np.mean([y_te[i, np.argsort(-y_te[i])[:5]].sum() for i in range(len(y_te))])),
    }

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print(f"=== 4. Evaluating M={args.budget} Strategies on official_val ===", flush=True)
    strategies = [
        ("DS_Rank_Gate", l_te, False),
        ("MarginalGain_Probe_Clean100", pred_te, False),
        ("Hybrid_Rank_plus_Probe", (l_te - l_te.mean(1, keepdims=True)) / (l_te.std(1, keepdims=True) + 1e-6) + 0.5 * (pred_te - pred_te.mean(1, keepdims=True)) / (pred_te.std(1, keepdims=True) + 1e-6), False),
        ("Oracle_GT_TinyCount", c_te + 1e-4 * l_te, True),
        ("Oracle_Counterfactual_DeltaTP", y_te + 1e-4 * c_te + 1e-6 * l_te, True),
    ]
    eval_rows = []
    for name, scores, is_oracle in strategies:
        print(f"  Evaluating {name}...", flush=True)
        q = eval_strategy(model, eval_gt, settings, device, scores, args.budget)
        row = {
            "strategy": name,
            "offline_oracle": is_oracle,
            "eval_split": "official_val",
            "budget": args.budget,
            "all_ap50_95": q["all_ap50_95"],
            "tiny_ap50_95": q["tiny_ap50_95"],
            "tiny_recall": q["tiny_recall"],
            "tiny_fp_per_image": q["tiny_fp_per_image"],
            "iso_fp_10_tiny_recall": q["tiny_recall_at_tiny_fp_10.0"],
        }
        eval_rows.append(row)
        print(f"  {name:30s} | AllAP={row['all_ap50_95']*100:5.2f} | TinyAP={row['tiny_ap50_95']*100:5.2f} | "
              f"TinyR={row['tiny_recall']*100:5.2f} | IsoFP10={row['iso_fp_10_tiny_recall']*100:5.2f}", flush=True)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    report = {"fit_split": "clean_100", "eval_split": "official_val", "correlations": corr_summary,
              "official_val_strategies": eval_rows}
    (OUT_DIR / "marginal_gain_pilot_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with (OUT_DIR / "marginal_gain_pilot_official_val.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_rows[0]))
        w.writeheader()
        w.writerows(eval_rows)
    print(f"Saved Marginal-Gain Pilot to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
