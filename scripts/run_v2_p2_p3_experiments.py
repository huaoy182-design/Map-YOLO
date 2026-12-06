"""Run zero-leakage Map-YOLO v2 experiments for Priority 2 (CTCF-Refine v2) and Priority 3 (Dynamic Budget)."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "journal_submission/04_Experiment_Results"))

import benchmark_controlled_fusion_and_testdev as controlled
from benchmark_external_baselines import fuse_sahi_nms
from map_yolo.benchmark_windows import sahi_windows
from map_yolo.ctcf_fusion import fuse_ctcf
from map_yolo.ctcf_refine_v2 import SoftRefineConfig, fuse_ctcf_refine_v2
from map_yolo.dynamic_budget import (
    DynamicBudgetPolicy,
    calibrate_dynamic_policy,
    canvas_utilities,
    unnormalized_p3_marginal_gains,
)
from run_journal_supplements import packed_locals
from run_revision_experiments import RANGES, REPLAY_GROUPS, Revision, _group_predictions, _quality
from run_route_b_final_benchmark import ROUTES, _rows, selection_cohort
from stage4_common import save_json

V2_P2_OUT = ROOT / "runs/v2_research/p2_ctcf_refine_v2"
V2_P3_OUT = ROOT / "runs/v2_research/p3_dynamic_budget"
GFLOPS_BY_K = (1.91073024, 14.37534144, 26.83995264)
MAX_REGULAR_DROP = 0.0015

SOFT_GRID = [
    (alpha, iou, margin, cut_px)
    for alpha in (0.25, 0.50, 0.75, 1.00)
    for iou in (0.65, 0.75, 0.85)
    for margin in (-0.05, 0.05)
    for cut_px in (0.0, 12.0)
]
LAMBDA_GRID = (0.01, 0.03, 0.05, 0.08, 0.12, 0.16, 0.22, 0.30, 0.45)


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _infer_shared_k8(gt, settings, config, *, include_ref: bool = True):
    """Run Scout (512), P3 K=8 selection, dual-canvas Sniper pack960, and optional Ref (T0_1280@1280)."""
    route = ROUTES[7]
    pipeline = controlled.ControlledPipeline(settings)
    selector = controlled.ControlledPipeline(dict(settings, budget=8))
    scorer = controlled.FinalQuality(gt, settings, config)

    cache = []
    ref_by_img = {}
    total = len(gt["images"])
    for idx, image in enumerate(gt["images"], 1):
        img_id = image["id"]
        pixels = controlled._decode(gt, image)
        shape = pixels.shape[:2]

        scout = pipeline.forward(pixels, route.scout, route.size, "scout",
                                 cap=settings["predict"]["max_det"],
                                 decoded=True, dense=False, semantic=True)
        base = _rows(scout.rows[:settings["base_cap"]])
        boxes, ref_side = selector._reliable(scout.rows, shape, None)
        selected = tuple(selector._select(route, shape, scout.rows, scout.p_obj, boxes, ref_side, None, None))
        windows = selected
        if len(windows) < 8:
            grid, _ = sahi_windows(shape, side=settings["crop_side"],
                                   overlap=settings["sahi_overlap"], budget=8 + len(windows))
            windows = tuple(dict.fromkeys((*windows, *grid)))[:8]

        gains = unnormalized_p3_marginal_gains(scout.p_obj, windows, shape, reliable_boxes=boxes)
        g1, g2 = canvas_utilities(gains)
        local = packed_locals(pipeline, pixels, route, windows, None)

        if include_ref:
            ref = pipeline.forward(pixels, controlled.REF.scout, controlled.REF.size, "baseline",
                                   cap=settings["predict"]["max_det"], decoded=True, dense=False)
            ref_by_img[img_id] = _to_array(_rows(ref.rows[:config.max_det]))

        cache.append(dict(
            image_id=img_id,
            shape=shape,
            scout=base,
            windows=windows,
            local=local,
            g1=g1,
            g2=g2,
        ))
        if idx % 100 == 0 or idx == total:
            print(f"Shared v2 inference: {idx}/{total}", flush=True)

    ref_budget = None
    if include_ref:
        ref_point = scorer._point(_group_predictions(ref_by_img, scorer), RANGES)
        ref_budget = {b: row["fp_per_image"] for b, row in scorer._point_by_band(ref_point).items()
                      if b in ("tiny", "all")}
    return scorer, cache, ref_budget


def _to_array(rows):
    if isinstance(rows, np.ndarray):
        return rows
    if not rows:
        return np.zeros((0, 6), dtype=np.float64)
    return np.array(
        [[*r["xyxy"], float(r["confidence"]), float(r["class_id"])] for r in rows],
        dtype=np.float64,
    )


def _by_image(cache, fn):
    return {item["image_id"]: _to_array(fn(item)) for item in cache}


def _per_image_tiny_tps(scorer, grouped):
    ev = scorer._point(grouped, [RANGES[1]])
    counts = {}
    for entry in ev.evalImgs:
        if entry is None:
            continue
        img_id = entry["image_id"]
        dt_matches = entry["dtMatches"][0]
        dt_ignore = entry["dtIgnore"][0]
        tps = int(((dt_matches > 0) & (~dt_ignore.astype(bool))).sum())
        counts[img_id] = counts.get(img_id, 0) + tps
    return counts


def run_all(revision, stages):
    rb8_cfg = revision.configs[REPLAY_GROUPS[1].route.name]
    cfg_k8 = replace(rb8_cfg, tau_by_budget={0: 0.20, 4: 0.20, 8: 0.20})

    # 1. Shared inference on clean_100 (used by both P2 and P3 calibration!)
    clean_gt, _ = selection_cohort(revision.lock["settings"])
    clean_scorer, clean_cache, _ = _infer_shared_k8(clean_gt, revision.settings, cfg_k8, include_ref=False)

    # 2. P2 Calibration on clean_100
    selected_p2 = []
    if "p2_refine_v2" in stages:
        V2_P2_OUT.mkdir(parents=True, exist_ok=True)
        clean_hits = clean_scorer.tiny_hits(_group_predictions(_by_image(clean_cache, lambda x: x["scout"]), clean_scorer))
        base_ctcf = _group_predictions(
            _by_image(clean_cache, lambda x: fuse_ctcf(x["scout"], x["local"][:4], x["windows"][:4],
                                                       x["shape"], budget=4, config=rb8_cfg)),
            clean_scorer,
        )
        base_cal = clean_scorer.calibration_score(base_ctcf, clean_hits, 0.0)
        ref_reg_ap = base_cal["regular_ap50_95"]

        trials = []
        for alpha, iou, margin, cut_px in SOFT_GRID:
            scfg = SoftRefineConfig(alpha=alpha, refine_iou=iou, refine_conf_margin=margin, min_cut_px=cut_px)
            grouped = _group_predictions(
                _by_image(clean_cache, lambda x: fuse_ctcf_refine_v2(
                    x["scout"], x["local"][:4], x["windows"][:4], x["shape"],
                    budget=4, config=rb8_cfg, soft_cfg=scfg,
                )),
                clean_scorer,
            )
            res = clean_scorer.calibration_score(grouped, clean_hits, ref_reg_ap - MAX_REGULAR_DROP)
            trials.append(dict(
                alpha=alpha, refine_iou=iou, refine_conf_margin=margin, min_cut_px=cut_px,
                tiny_ap50_95=res["tiny_ap50_95"],
                regular_ap50_95=res["regular_ap50_95"],
                regular_ap_drop=ref_reg_ap - res["regular_ap50_95"],
                lost=res["lost"],
                zero_loss_eligible=bool(res["eligible"]),
                gain_tiny_ap=res["tiny_ap50_95"] - base_cal["tiny_ap50_95"],
            ))

        zero_loss = [t for t in trials if t["zero_loss_eligible"]]
        best_zero_loss = max(zero_loss, key=lambda t: t["tiny_ap50_95"]) if zero_loss else None
        reg_ok = [t for t in trials if t["regular_ap_drop"] <= MAX_REGULAR_DROP]
        best_low_loss = min(reg_ok, key=lambda t: (t["lost"], -t["tiny_ap50_95"]))
        best_ap = max(reg_ok, key=lambda t: (t["tiny_ap50_95"], -t["lost"]))

        save_json(V2_P2_OUT / "frozen-ctcf-refine-v2.json", dict(
            base_ctcf_clean100=base_cal,
            zero_loss_feasible=best_zero_loss is not None,
            best_zero_loss=best_zero_loss,
            best_low_loss=best_low_loss,
            best_ap=best_ap,
            trials=trials,
        ))
        _write_csv(V2_P2_OUT / "clean100_soft_grid.csv", trials)

        selected_p2.append(("CTCF_Base", None))
        selected_p2.append(("CTCF_Refine_v1_Hard", SoftRefineConfig(
            alpha=1.0, refine_iou=0.55, refine_conf_margin=-0.05, min_cut_px=0.0)))
        if best_zero_loss is not None:
            selected_p2.append(("CTCF_Refine_v2_ZeroLoss", SoftRefineConfig(
                alpha=best_zero_loss["alpha"], refine_iou=best_zero_loss["refine_iou"],
                refine_conf_margin=best_zero_loss["refine_conf_margin"], min_cut_px=best_zero_loss["min_cut_px"],
            )))
        else:
            selected_p2.append(("CTCF_Refine_v2_MinLoss", SoftRefineConfig(
                alpha=best_low_loss["alpha"], refine_iou=best_low_loss["refine_iou"],
                refine_conf_margin=best_low_loss["refine_conf_margin"], min_cut_px=best_low_loss["min_cut_px"],
            )))
        selected_p2.append(("CTCF_Refine_v2_BestAP", SoftRefineConfig(
            alpha=best_ap["alpha"], refine_iou=best_ap["refine_iou"],
            refine_conf_margin=best_ap["refine_conf_margin"], min_cut_px=best_ap["min_cut_px"],
        )))
        print(f"P2 clean_100 calibration complete (zero_loss_feasible={best_zero_loss is not None})", flush=True)

    # 3. P3 Calibration on clean_100
    frozen_policies = []
    if "p3_dynamic_budget" in stages:
        V2_P3_OUT.mkdir(parents=True, exist_ok=True)
        gt_tiny_by_img = {}
        for ann in clean_gt["annotations"]:
            if ann.get("iscrowd", 0) or ann.get("ignore", 0):
                continue
            img_id = ann["image_id"]
            sx, sy = clean_scorer.scales[img_id]
            if ann["area"] * sx * sy < 12.0 ** 2:
                gt_tiny_by_img[img_id] = gt_tiny_by_img.get(img_id, 0) + 1

        tps_by_k = {}
        for k in (0, 4, 8):
            preds = _by_image(clean_cache, lambda x, kk=k: fuse_ctcf(
                x["scout"], x["local"][:kk], x["windows"][:kk], x["shape"], budget=kk, config=cfg_k8
            ))
            tps_by_k[k] = _per_image_tiny_tps(clean_scorer, _group_predictions(preds, clean_scorer))

        records = [
            dict(
                image_id=x["image_id"], g1=x["g1"], g2=x["g2"],
                tp0=tps_by_k[0].get(x["image_id"], 0),
                tp4=tps_by_k[4].get(x["image_id"], 0),
                tp8=tps_by_k[8].get(x["image_id"], 0),
                gt_tiny=gt_tiny_by_img.get(x["image_id"], 0),
            )
            for x in clean_cache
        ]
        for lam in LAMBDA_GRID:
            pol, stats = calibrate_dynamic_policy(records, lam=lam, gflops_by_k=GFLOPS_BY_K)
            frozen_policies.append(dict(policy=asdict(pol), clean100_stats=stats))
        save_json(V2_P3_OUT / "frozen-dynamic-policies.json", dict(policies=frozen_policies))
        print(f"P3 clean_100 calibration complete ({len(frozen_policies)} lambda policies)", flush=True)

    # 4. Single shared holdout pass on official_val (548) and test-dev (1610) for BOTH P2 and P3!
    p2_rows, p3_rows = [], []
    gflops_map = {0: GFLOPS_BY_K[0], 4: GFLOPS_BY_K[1], 8: GFLOPS_BY_K[2]}
    for split in ("official_val", "test-dev"):
        gt, _, _ = revision.split(split)
        scorer, cache, ref_budget = _infer_shared_k8(gt, revision.settings, cfg_k8, include_ref=True)
        scout_hits = scorer.tiny_hits(_group_predictions(_by_image(cache, lambda x: x["scout"]), scorer))

        if "p2_refine_v2" in stages:
            for label, scfg in selected_p2:
                if scfg is None:
                    by_img = _by_image(cache, lambda x: fuse_ctcf(
                        x["scout"], x["local"][:4], x["windows"][:4], x["shape"], budget=4, config=rb8_cfg))
                else:
                    by_img = _by_image(cache, lambda x: fuse_ctcf_refine_v2(
                        x["scout"], x["local"][:4], x["windows"][:4], x["shape"],
                        budget=4, config=rb8_cfg, soft_cfg=scfg,
                    ))
                q, _ = _quality(scorer, _group_predictions(by_img, scorer), scout_hits, ref_budget, cache_tiny=False)
                p2_rows.append(dict(
                    split=split, method=label,
                    alpha=(0.0 if scfg is None else scfg.alpha),
                    refine_iou=(None if scfg is None else scfg.refine_iou),
                    refine_conf_margin=(None if scfg is None else scfg.refine_conf_margin),
                    min_cut_px=(None if scfg is None else scfg.min_cut_px),
                    **q,
                ))

        if "p3_dynamic_budget" in stages:
            fused_by_k = {}
            for fusion in ("CTCF", "NMS"):
                for k in (0, 4, 8):
                    per_img = {}
                    for x in cache:
                        if fusion == "CTCF":
                            dets = fuse_ctcf(x["scout"], x["local"][:k], x["windows"][:k],
                                             x["shape"], budget=k, config=cfg_k8)
                        else:
                            dets = fuse_sahi_nms(x["scout"], x["local"][:k], iou_thr=0.50,
                                                 max_det=cfg_k8.max_det)
                        per_img[x["image_id"]] = _to_array(dets)
                    fused_by_k[(fusion, k)] = per_img

            eval_specs = [("Fixed_K0", None, 0), ("Fixed_K4", None, 4), ("Fixed_K8", None, 8)]
            for entry in frozen_policies:
                pol = DynamicBudgetPolicy(**entry["policy"])
                eval_specs.append((f"Dynamic_lam_{pol.lam:.2f}", pol, None))

            for label, pol, fixed_k in eval_specs:
                ks = [fixed_k if pol is None else pol.decide(x["g1"], x["g2"]) for x in cache]
                mean_k = float(np.mean(ks))
                mean_gflops = float(np.mean([gflops_map[k] for k in ks]))
                frac_k0 = float(np.mean([k == 0 for k in ks]))
                frac_k4 = float(np.mean([k == 4 for k in ks]))
                frac_k8 = float(np.mean([k == 8 for k in ks]))
                for fusion in ("CTCF", "NMS"):
                    by_img = {x["image_id"]: fused_by_k[(fusion, k)][x["image_id"]] for x, k in zip(cache, ks)}
                    q, _ = _quality(scorer, _group_predictions(by_img, scorer), scout_hits, ref_budget, cache_tiny=False)
                    p3_rows.append(dict(
                        split=split, method=label, fusion=fusion,
                        lam=(None if pol is None else pol.lam),
                        tau_c1=(None if pol is None else pol.tau_c1),
                        tau_c2=(None if pol is None else pol.tau_c2),
                        mean_k=mean_k, mean_gflops=mean_gflops,
                        frac_k0=frac_k0, frac_k4=frac_k4, frac_k8=frac_k8,
                        **q,
                    ))

    if p2_rows:
        _write_csv(V2_P2_OUT / "ctcf_refine_v2_holdout.csv", p2_rows)
        save_json(V2_P2_OUT / "ctcf_refine_v2_holdout.json", dict(rows=p2_rows))
        print(f"Saved P2 CTCF-Refine v2 holdout results to {V2_P2_OUT}", flush=True)
    if p3_rows:
        _write_csv(V2_P3_OUT / "dynamic_budget_holdout.csv", p3_rows)
        save_json(V2_P3_OUT / "dynamic_budget_holdout.json", dict(rows=p3_rows))
        print(f"Saved P3 Dynamic Budget holdout results to {V2_P3_OUT}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("p2_refine_v2", "p3_dynamic_budget", "all"), default="all")
    parser.add_argument("--t0-1280-weights", type=Path, default=controlled.DEFAULT_T0_1280)
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    args = parser.parse_args()
    revision = Revision(args)
    stages = ("p2_refine_v2", "p3_dynamic_budget") if args.stage == "all" else (args.stage,)
    run_all(revision, stages)
