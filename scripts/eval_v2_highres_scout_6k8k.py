"""Evaluate High-Resolution Scout (1024/1280) and Hierarchical 2x2 Scout on 6K-8K Stitched DOTA."""

from __future__ import annotations

import csv
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from stage4_common import ROOT, save_json, sha256
from benchmark_dota_cross_dataset import (
    DATA_ROOT as DOTA_ROOT,
    SCORE_THRESHOLD,
    TINY_AREA,
    evaluate_vehicles,
    remap_vehicles,
)
from eval_v2_unified_system import (
    CANVAS_SIZE,
    FROZEN_POLICIES,
    MIB,
    P234,
    REFINE,
    ROUTE,
    SEED,
    UnifiedPipeline,
    fuse,
    load_policies,
    stitch_dota,
)
from map_yolo.ctcf_refine_v2 import fuse_ctcf_refine_v2
from map_yolo.dynamic_budget import unnormalized_p3_marginal_gains
from run_route_b_final_benchmark import _rows, _validate_freeze

OUT = ROOT / "runs/v2_research/highres_scout_6k8k"
P234_WEIGHTS = ROOT / "runs/v2_research/p1_sniper_p2/Sniper_p234_decoupled_e60_s42/weights/best.pt"


def _nms_xyxy(rows, iou_thr=0.55, max_det=1000):
    """Class-aware greedy NMS on list of dict detection rows."""
    if len(rows) <= 1:
        return rows
    order = sorted(range(len(rows)), key=lambda i: rows[i]["confidence"], reverse=True)
    kept = []
    by_cls = {}
    for idx in order:
        r = rows[idx]
        c = r["class_id"]
        b = r["xyxy"]
        area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        suppressed = False
        for kb, karea in by_cls.get(c, ()):
            ix1 = max(b[0], kb[0])
            iy1 = max(b[1], kb[1])
            ix2 = min(b[2], kb[2])
            iy2 = min(b[3], kb[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter > 0.0:
                union = area + karea - inter
                if union > 0.0 and (inter / union) >= iou_thr:
                    suppressed = True
                    break
        if not suppressed:
            kept.append(r)
            by_cls.setdefault(c, []).append((b, area))
            if len(kept) >= max_det:
                break
    return kept


def _quadrants(shape, overlap=64):
    h, w = shape
    my, mx = h // 2, w // 2
    oy, ox = min(overlap, my // 2), min(overlap, mx // 2)
    return [
        (0, 0, mx + ox, my + oy),
        (mx - ox, 0, w, my + oy),
        (0, my - oy, mx + ox, h),
        (mx - ox, my - oy, w, h),
    ]


def run_single_pass(pipeline, pixels, model, imgsz, config):
    rows, _ = pipeline.infer_frame_input(pixels, model, imgsz, "baseline", None, None, cap=config.max_det)
    return _rows(rows), 0, 0


def run_highres_scout(pipeline, pixels, sniper_model, scout_size, budget, config, *, dynamic_tau=None):
    shape = pixels.shape[:2]
    rows, p_obj = pipeline.infer_frame_input(
        pixels, ROUTE.scout, scout_size, "scout", None, None,
        cap=pipeline.cfg["predict"]["max_det"], semantic=True,
    )
    reliable, reference_side = pipeline._reliable(rows, shape, None)
    windows = pipeline._select(ROUTE, shape, rows, p_obj, reliable, reference_side, None, None)
    gains = unnormalized_p3_marginal_gains(p_obj, windows, shape, reliable_boxes=reliable)
    if dynamic_tau is not None:
        chosen_k = 0
        for start in range(0, min(len(gains), budget), 4):
            if sum(gains[start:start + 4]) >= dynamic_tau:
                chosen_k = start + 4
            else:
                break
        k = min(chosen_k, len(windows))
    else:
        k = min(budget, len(windows))
    selected = windows[:k]
    base = _rows(rows[:pipeline.cfg["base_cap"]])
    local = pipeline.locals(pixels, sniper_model, selected) if selected else []
    fused = fuse_ctcf_refine_v2(base, local, selected, shape, budget=k, config=config, soft_cfg=REFINE)
    return fused, len(selected), k


def run_hier_scout(pipeline, pixels, sniper_model, quad_size, budget, config, *, dynamic_tau=None):
    """2x2 Quadrant Hierarchical Scout -> Global P3 marginal-gain ranking -> P234 Sniper -> CTCF-Refine v2."""
    shape = pixels.shape[:2]
    all_base = []
    candidates = []  # (gain, global_window)
    per_quad_budget = max(4, (budget + 1) // 2)
    old_budget = pipeline.cfg["budget"]
    pipeline.cfg["budget"] = per_quad_budget
    try:
        for qx1, qy1, qx2, qy2 in _quadrants(shape, overlap=64):
            patch = pixels[qy1:qy2, qx1:qx2]
            qshape = patch.shape[:2]
            rows, p_obj = pipeline.infer_frame_input(
                patch, ROUTE.scout, quad_size, "scout", None, None,
                cap=pipeline.cfg["predict"]["max_det"], semantic=True,
            )
            reliable, ref_side = pipeline._reliable(rows, qshape, None)
            qwins = pipeline._select(ROUTE, qshape, rows, p_obj, reliable, ref_side, None, None)
            qgains = unnormalized_p3_marginal_gains(p_obj, qwins, qshape, reliable_boxes=reliable)
            # Translate base detections to global scene coordinates
            all_base.extend(_rows(rows[:pipeline.cfg["base_cap"]], dx=qx1, dy=qy1))
            for wbox, gain in zip(qwins, qgains):
                wx1, wy1, wx2, wy2 = wbox
                gbox = (int(wx1 + qx1), int(wy1 + qy1), int(wx2 + qx1), int(wy2 + qy1))
                candidates.append((float(gain), gbox))
    finally:
        pipeline.cfg["budget"] = old_budget

    base = _nms_xyxy(all_base, iou_thr=0.55, max_det=config.max_det)
    # Deduplicate overlapping windows across quadrant seams & rank globally by P3 marginal gain
    candidates.sort(key=lambda item: item[0], reverse=True)
    ranked_windows = []
    ranked_gains = []
    for gain, box in candidates:
        bx1, by1, bx2, by2 = box
        barea = max(1, (bx2 - bx1) * (by2 - by1))
        dup = False
        for ex1, ey1, ex2, ey2 in ranked_windows:
            inter = max(0, min(bx2, ex2) - max(bx1, ex1)) * max(0, min(by2, ey2) - max(by1, ey1))
            if inter / barea >= 0.50:
                dup = True
                break
        if not dup:
            ranked_windows.append(box)
            ranked_gains.append(gain)
            if len(ranked_windows) >= budget:
                break

    if dynamic_tau is not None:
        chosen_k = 0
        for start in range(0, min(len(ranked_gains), budget), 4):
            if sum(ranked_gains[start:start + 4]) >= dynamic_tau:
                chosen_k = start + 4
            else:
                break
        k = min(chosen_k, len(ranked_windows))
    else:
        k = min(budget, len(ranked_windows))

    selected = ranked_windows[:k]
    local = pipeline.locals(pixels, sniper_model, selected) if selected else []
    fused = fuse_ctcf_refine_v2(base, local, selected, shape, budget=k, config=config, soft_cfg=REFINE)
    return fused, len(selected), k


def evaluate_spec(scenes, spec, settings, config):
    mode = spec["mode"]
    crop_side = spec.get("crop_side", 640)
    max_k = spec.get("budget", 12)
    pipeline = UnifiedPipeline(dict(settings, half=True, budget=max_k, crop_side=crop_side))
    elapsed, windows, predictions, peaks, budgets = [], [], [], [], Counter()

    def _call(pixels):
        if mode == "single":
            return run_single_pass(pipeline, pixels, ROUTE.scout, spec["imgsz"], config)
        if mode == "highres_scout":
            return run_highres_scout(
                pipeline, pixels, P234, spec["scout_size"], max_k, config,
                dynamic_tau=spec.get("dynamic_tau"),
            )
        if mode == "hier_scout":
            return run_hier_scout(
                pipeline, pixels, P234, spec["scout_size"], max_k, config,
                dynamic_tau=spec.get("dynamic_tau"),
            )
        raise ValueError(mode)

    for idx, scene in enumerate(scenes):
        pixels = scene.pixels()
        if idx == 0:
            # Warmup
            if mode == "single":
                pipeline.detector(ROUTE.scout, spec["imgsz"])
            else:
                pipeline.detector(ROUTE.scout, spec["scout_size"])
                sniper = pipeline.detector(P234, CANVAS_SIZE)
                warm = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 114, dtype=np.uint8)
                sniper.raw(sniper.prepare(warm))
            _call(pixels)
        pipeline.sync()
        torch.cuda.reset_peak_memory_stats(pipeline.device)
        t0 = perf_counter()
        rows, count, k = _call(pixels)
        pipeline.sync()
        elapsed.append((perf_counter() - t0) * 1000.0)
        peaks.append(torch.cuda.max_memory_allocated(pipeline.device) / MIB)
        predictions.append(remap_vehicles(rows))
        windows.append(count)
        budgets[k] += 1
        del pixels

    metrics = evaluate_vehicles(predictions, [s.boxes for s in scenes])
    return dict(
        status="ok",
        **metrics,
        mean_windows=float(np.mean(windows)),
        peak_vram_mib=float(max(peaks)),
        median_latency_ms=float(np.median(elapsed)),
        p90_latency_ms=float(np.percentile(elapsed, 90)),
        budget_hist=dict(sorted(budgets.items())),
    )


def main():
    lock, digest, configs, _ = _validate_freeze()
    frozen = lock["settings"]
    device = "cuda:0"
    weights = dict(frozen["weights"], **{P234: str(P234_WEIGHTS.resolve(strict=True))})
    settings = dict(frozen, device=device, weights=weights)
    initial = configs[ROUTE.name]
    tau_4 = initial.tau_by_budget[4]
    config = replace(initial, tau_by_budget={k: tau_4 for k in (0, 4, 8, 12, 16, 20)})
    policies = load_policies(FROZEN_POLICIES)
    tau_c2_005 = policies[0.05].tau_c2

    scenes = stitch_dota(DOTA_ROOT)
    print(f"Loaded {len(scenes)} stitched 6K-8K DOTA scenes", flush=True)

    specs = [
        dict(name="Full-1280", mode="single", imgsz=1280),
        dict(name="Full-2560", mode="single", imgsz=2560),
        dict(name="Full-4096", mode="single", imgsz=4096),
        dict(name="Full-6144", mode="single", imgsz=6144),
        dict(name="Full-8192", mode="single", imgsz=8192),
        dict(name="Map-YOLO v2 (Scout-1024, K=12)", mode="highres_scout", scout_size=1024, budget=12, crop_side=640),
        dict(name="Map-YOLO v2 (Scout-1280, K=12)", mode="highres_scout", scout_size=1280, budget=12, crop_side=640),
        dict(name="Map-YOLO v2 (Hier-2x2@1024, K=12)", mode="hier_scout", scout_size=1024, budget=12, crop_side=640),
        dict(name="Map-YOLO v2 (Hier-2x2@1024, K=16)", mode="hier_scout", scout_size=1024, budget=16, crop_side=640),
        dict(name="Map-YOLO v2 (Hier-2x2@1024, Dyn<=16)", mode="hier_scout", scout_size=1024, budget=16, crop_side=640, dynamic_tau=tau_c2_005),
        dict(name="Map-YOLO v2 (Hier-2x2@1280, K=16)", mode="hier_scout", scout_size=1280, budget=16, crop_side=640),
        dict(name="Map-YOLO v2 (Hier-2x2@1280, Dyn<=16)", mode="hier_scout", scout_size=1280, budget=16, crop_side=640, dynamic_tau=tau_c2_005),
    ]

    rows = []
    for spec in specs:
        print(f"Running {spec['name']} ...", flush=True)
        try:
            res = evaluate_spec(scenes, spec, settings, config)
        except torch.cuda.OutOfMemoryError as err:
            res = dict(status="cuda_oom", error=str(err)[:200])
        torch.cuda.empty_cache()
        row = dict(
            method=spec["name"],
            mode=spec["mode"],
            scout_or_input_px=spec.get("imgsz") or spec.get("scout_size"),
            max_budget=spec.get("budget", 0),
            crop_px=spec.get("crop_side"),
            **res,
        )
        rows.append(row)
        if res["status"] == "ok":
            print(
                f"  -> AllAP={res['all_ap50_95']*100:.2f}% | TinyAP={res['tiny_ap50_95']*100:.2f}% | "
                f"TinyAP50={res['tiny_ap50']*100:.2f}% | TinyRec={res['tiny_recall']*100:.2f}% | "
                f"E[K]={res['mean_windows']:.2f} | VRAM={res['peak_vram_mib']:.1f} MiB | "
                f"Med={res['median_latency_ms']:.1f} ms | P90={res['p90_latency_ms']:.1f} ms",
                flush=True,
            )
        else:
            print(f"  -> {res['status']}: {res.get('error', '')}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    csv_path = OUT / "dota_6k8k_highres_scout.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    save_json(
        OUT / "dota_6k8k_highres_scout.json",
        dict(
            protocol=dict(
                route_b_freeze_sha256=digest,
                p234_sha256=sha256(P234_WEIGHTS),
                gpu=torch.cuda.get_device_name(device),
                torch=torch.__version__,
                scene_seed=SEED,
                scenes=len(scenes),
                tiny_hbb_max_area=TINY_AREA,
                tiny_recall_score=SCORE_THRESHOLD,
                max_det=config.max_det,
                tau_c2_005=tau_c2_005,
            ),
            rows=rows,
        ),
    )
    print(f"Saved {csv_path}", flush=True)


if __name__ == "__main__":
    main()
