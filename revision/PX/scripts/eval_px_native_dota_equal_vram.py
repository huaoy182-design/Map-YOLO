"""PX Section 4.1 & 4.2 Native DOTA-v1.0 Equal-VRAM Benchmark vs Sequential Batch-1 SAHI.

Evaluates on NATIVE DOTA-v1.0 validation imagery (strictly separated from synthetic stitched mosaics),
stratified by native resolution (<2048, 2048-4095, 4096-5999, >=6000 up to 13383x4287) and including
vehicle-empty scenes to quantify false-positive control & dynamic skipping!

Every method runs inside an ISOLATED spawned CUDA subprocess with 100% physical VRAM allocator cap,
measuring:
- Peak PyTorch allocated & reserved VRAM (MiB) + device mem_get_info
- Peak Host Process RSS memory (MiB) via Windows Win32 GetProcessMemoryInfo
- Stage-by-stage timing (read/decode, scout_gpu, select, pack+sniper_gpu, fusion, total)
- Same-detector window strategy controls (all using T0_640) AND best-pipeline (T0_640 Scout + Sniper-P234):
  * Full-1280 (Dense feasible)
  * Full-2560 (Dense high-VRAM)
  * Sequential-SAHI-640 (batch=1, strict buffer reuse, overlap=0.2 — strongest low-VRAM counterexample!)
  * Fixed-Grid-Equal-K (uniform grid capped at K=12)
  * PX-Scout1024-K12 (CTCF-Confirm, Old CTCF, NMS, WBF)
  * PX-Hier2x2@1280-Dyn<=16 (CTCF-Confirm, Old CTCF, NMS)
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import multiprocessing as mp
import os
import sys
import traceback
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import cv2
import numpy as np
import torch
from PIL import Image

from benchmark_dota_cross_dataset import (
    DOTA_VEHICLES,
    SCORE_THRESHOLD,
    TINY_AREA,
    evaluate_vehicles,
    obb_to_hbb,
    remap_vehicles,
)
from benchmark_external_baselines import full_sahi_grid, fuse_sahi_nms
from eval_route1_ctcf_confirm_and_6k8k import StaticPipeline, rank_windows
from eval_v2_highres_scout_6k8k import P234_WEIGHTS, _nms_xyxy, _quadrants
from eval_v2_unified_system import (
    CANVAS_SIZE,
    DOTA_ROOT,
    FROZEN_POLICIES,
    MIB,
    P234,
    ROUTE,
    V1,
    fuse,
    load_policies,
)
from map_yolo.dynamic_budget import unnormalized_p3_marginal_gains
from run_route_b_final_benchmark import _rows, _validate_freeze
from stage4_common import imread

OUT_DIR = ROOT / "revision/PX/results/native_dota_equal_vram"


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def host_rss_mib() -> tuple[float, float]:
    """Return (current_rss_mib, peak_rss_mib) on Windows without external deps."""
    pmc = _PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(pmc)
    hproc = ctypes.windll.kernel32.GetCurrentProcess()
    if ctypes.windll.psapi.GetProcessMemoryInfo(hproc, ctypes.byref(pmc), pmc.cb):
        return pmc.WorkingSetSize / MIB, pmc.PeakWorkingSetSize / MIB
    return 0.0, 0.0


@dataclass(frozen=True)
class NativeSpec:
    name: str
    mode: str  # dense | seq_sahi | fixed_grid | px_scout | px_hier
    size: int = 1280
    budget: int = 0
    dynamic: bool = False
    fusion: str = "CTCF-Confirm"
    crop_model: str = P234  # P234 or T0_640 (for same-detector control)
    crop_side: int = 640


NATIVE_SPECS = [
    NativeSpec("Full_1280_Dense", mode="dense", size=1280, fusion="none", crop_model=ROUTE.scout),
    NativeSpec("Full_2560_Dense", mode="dense", size=2560, fusion="none", crop_model=ROUTE.scout),
    NativeSpec("Seq_SAHI_640_T0_640", mode="seq_sahi", size=640, fusion="NMS", crop_model=ROUTE.scout, crop_side=640),
    NativeSpec("Seq_SAHI_640_SniperP234", mode="seq_sahi", size=640, fusion="NMS", crop_model=P234, crop_side=640),
    NativeSpec("FixedGrid_K12_T0_640_Confirm", mode="fixed_grid", size=1024, budget=12, fusion="CTCF-Confirm", crop_model=ROUTE.scout, crop_side=640),
    NativeSpec("PX_Scout1024_K12_T0_640_Confirm", mode="px_scout", size=1024, budget=12, fusion="CTCF-Confirm", crop_model=ROUTE.scout, crop_side=640),
    NativeSpec("PX_Scout1024_K12_P234_Confirm", mode="px_scout", size=1024, budget=12, fusion="CTCF-Confirm", crop_model=P234, crop_side=640),
    NativeSpec("PX_Scout1024_K12_P234_OldCTCF", mode="px_scout", size=1024, budget=12, fusion="Old CTCF", crop_model=P234, crop_side=640),
    NativeSpec("PX_Scout1024_K12_P234_NMS", mode="px_scout", size=1024, budget=12, fusion="NMS", crop_model=P234, crop_side=640),
    NativeSpec("PX_Hier2x2_1280_Dyn16_P234_Confirm", mode="px_hier", size=1280, budget=16, dynamic=True, fusion="CTCF-Confirm", crop_model=P234, crop_side=640),
    NativeSpec("PX_Hier2x2_1280_Dyn16_P234_OldCTCF", mode="px_hier", size=1280, budget=16, dynamic=True, fusion="Old CTCF", crop_model=P234, crop_side=640),
    NativeSpec("PX_Hier2x2_1280_Dyn16_P234_NMS", mode="px_hier", size=1280, budget=16, dynamic=True, fusion="NMS", crop_model=P234, crop_side=640),
]


def load_native_dota_cohort(root: Path, min_side: int = 2048, include_empty: bool = True):
    """Load native DOTA-v1.0 val scenes with max(W, H) >= min_side."""
    items = []
    for path in sorted((root / "images/val").iterdir()):
        if path.suffix.lower() not in {".jpg", ".png"}:
            continue
        with Image.open(path) as im:
            w, h = im.size
        if max(w, h) < min_side:
            continue
        label = root / "labels/val" / f"{path.stem}.txt"
        boxes = []
        if label.is_file():
            for line in label.read_text(encoding="utf-8").splitlines():
                b = obb_to_hbb(line, w, h)
                if b is not None:
                    boxes.append(b)
        if not include_empty and not boxes:
            continue
        arr = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        tiny_n = int(np.count_nonzero((arr[:, 2] - arr[:, 0]) * (arr[:, 3] - arr[:, 1]) <= TINY_AREA)) if len(arr) else 0
        items.append({
            "file_name": path.name,
            "path": str(path),
            "width": w,
            "height": h,
            "max_side": max(w, h),
            "boxes": arr,
            "vehicles": len(arr),
            "tiny_vehicles": tiny_n,
        })
    return items


def _area_fraction_covered(windows, w: int, h: int) -> float:
    if not windows:
        return 0.0
    total = sum(max(0, x2 - x1) * max(0, y2 - y1) for x1, y1, x2, y2 in windows)
    return float(total) / float(max(1, w * h))


def _target_window_coverage(gt_boxes: np.ndarray, windows) -> tuple[int, int]:
    if not len(gt_boxes):
        return 0, 0
    tiny_mask = (gt_boxes[:, 2] - gt_boxes[:, 0]) * (gt_boxes[:, 3] - gt_boxes[:, 1]) <= TINY_AREA
    tboxes = gt_boxes[tiny_mask]
    if not len(tboxes) or not windows:
        return 0, int(len(tboxes))
    warr = np.asarray(windows, dtype=np.float64)
    iw = np.minimum(tboxes[:, None, 2], warr[None, :, 2]) - np.maximum(tboxes[:, None, 0], warr[None, :, 0])
    ih = np.minimum(tboxes[:, None, 3], warr[None, :, 3]) - np.maximum(tboxes[:, None, 1], warr[None, :, 1])
    inter = np.clip(iw, 0.0, None) * np.clip(ih, 0.0, None)
    tarea = (tboxes[:, 2] - tboxes[:, 0]) * (tboxes[:, 3] - tboxes[:, 1])
    covered = int(np.count_nonzero(inter.max(axis=1) >= 0.5 * tarea))
    return covered, int(len(tboxes))


def _worker(conn, cohort_meta, spec: NativeSpec, settings: dict, config, threshold: float):
    """Isolated CUDA worker measuring peak alloc/reserved VRAM, host RSS, latency, and predictions."""
    try:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))
        device = torch.device(settings["device"])
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(1.0, device)
        torch.set_num_threads(1)
        cv2.setNumThreads(0)

        pipe = StaticPipeline(settings, graph=True)
        # Warmup CUDA Graph(s) for exact static shapes used by this method
        if spec.mode == "dense":
            det = pipe.detector(ROUTE.scout, spec.size)
            pipe.capture(det, 1, spec.size)
        elif spec.mode == "seq_sahi":
            det = pipe.detector(spec.crop_model, spec.crop_side)
            pipe.capture(det, 1, spec.crop_side)
        else:
            scout = pipe.detector(ROUTE.scout, spec.size)
            sniper = pipe.detector(spec.crop_model, CANVAS_SIZE)
            pipe.capture(scout, 1, spec.size)
            pipe.capture(sniper, 1, CANVAS_SIZE)

        per_image_rows = []
        preds = []
        torch.cuda.reset_peak_memory_stats(device)

        for idx, item in enumerate(cohort_meta):
            t_read0 = perf_counter()
            pixels = imread(Path(item["path"]))
            t_read1 = perf_counter()
            h, w = pixels.shape[:2]

            pipe.sync()
            torch.cuda.reset_peak_memory_stats(device)
            t0 = perf_counter()
            times = {"prep_ms": 0.0, "scout_gpu_ms": 0.0, "scout_post_ms": 0.0, "select_ms": 0.0, "pack_and_sniper_gpu_ms": 0.0, "fusion_ms": 0.0}
            windows = ()

            if spec.mode == "dense":
                rows, _ = pipe.scout_batch([pixels], spec, times)[0]
                t_f0 = perf_counter()
                dets = _rows(rows)
                times["fusion_ms"] = (perf_counter() - t_f0) * 1000.0
            elif spec.mode == "seq_sahi":
                t_sel0 = perf_counter()
                windows = tuple(full_sahi_grid((h, w), side=spec.crop_side, overlap=0.2))
                times["select_ms"] = (perf_counter() - t_sel0) * 1000.0
                det = pipe.detector(spec.crop_model, spec.crop_side)
                local = []
                t_sn0 = perf_counter()
                for x1, y1, x2, y2 in windows:
                    patch = pixels[y1:y2, x1:x2]
                    tensor = pipe.prepare_batch([patch], det)
                    raw = pipe.forward(det, tensor)
                    rows_t, _ = pipe.decode_batch(det, raw, [patch.shape[:2]], cap=settings["window_cap"], semantic=False)[0]
                    local.append(_rows(rows_t, dx=x1, dy=y1))
                pipe.sync()
                times["pack_and_sniper_gpu_ms"] = (perf_counter() - t_sn0) * 1000.0
                t_f0 = perf_counter()
                dets = fuse_sahi_nms([], local, max_det=config.max_det)
                times["fusion_ms"] = (perf_counter() - t_f0) * 1000.0
            elif spec.mode == "fixed_grid":
                # Scout + uniform grid capped at budget K, packed into 2x2 canvases!
                decoded = pipe.scout_batch([pixels], spec, times)[0]
                rows, _ = decoded
                base = _rows(rows[:settings["base_cap"]])
                t_sel0 = perf_counter()
                all_grid = full_sahi_grid((h, w), side=spec.crop_side, overlap=0.1)
                if len(all_grid) > spec.budget:
                    pick_idx = np.linspace(0, len(all_grid) - 1, spec.budget, dtype=int)
                    windows = tuple(all_grid[i] for i in pick_idx)
                else:
                    windows = tuple(all_grid)
                times["select_ms"] = (perf_counter() - t_sel0) * 1000.0
                t_sn0 = perf_counter()
                groups = [windows[i : i + 4] for i in range(0, len(windows), 4)]
                local = []
                # Temporarily bind sniper model
                sniper_det = pipe.detector(spec.crop_model, CANVAS_SIZE)
                for g in groups:
                    local.extend(_sniper_one_canvas(pipe, sniper_det, pixels, g, settings))
                pipe.sync()
                times["pack_and_sniper_gpu_ms"] = (perf_counter() - t_sn0) * 1000.0 if windows else 0.0
                t_f0 = perf_counter()
                dets = fuse("CTCF_Refine_v2", base, local, windows, (h, w), len(windows), config)
                times["fusion_ms"] = (perf_counter() - t_f0) * 1000.0
            else:
                # PX Scout (single or hierarchical 2x2) + P3 prior + packed sniper + fusion
                is_hier = spec.mode == "px_hier"
                quadrants = _quadrants((h, w)) if is_hier else [(0, 0, w, h)]
                base, candidates = [], []
                for qx1, qy1, qx2, qy2 in quadrants:
                    patch = pixels[qy1:qy2, qx1:qx2]
                    rows, heatmap = pipe.scout_batch([patch], spec, times)[0]
                    t_sel0 = perf_counter()
                    shape_p = patch.shape[:2]
                    reliable, ref_side = pipe._reliable(rows, shape_p, None)
                    wins_p = pipe._select(ROUTE, shape_p, rows, heatmap, reliable, ref_side, None, None)
                    gains = unnormalized_p3_marginal_gains(heatmap, wins_p, shape_p, reliable_boxes=reliable)
                    base.extend(_rows(rows[:settings["base_cap"]], dx=qx1, dy=qy1))
                    candidates.extend((float(g), (x1 + qx1, y1 + qy1, x2 + qx1, y2 + qy1)) for g, (x1, y1, x2, y2) in zip(gains, wins_p))
                    times["select_ms"] += (perf_counter() - t_sel0) * 1000.0
                t_sel1 = perf_counter()
                # Rank windows with overlap exclusion for hier
                @dataclass(frozen=True)
                class _TmpSpec:
                    hierarchy: bool
                    budget: int
                ranked = rank_windows(candidates, _TmpSpec(is_hier, spec.budget))
                k = len(ranked)
                if spec.dynamic:
                    k = 0
                    for i in range(0, len(ranked), 4):
                        if sum(g for g, _ in ranked[i : i + 4]) < threshold:
                            break
                        k = min(i + 4, len(ranked))
                windows = tuple(box for _, box in ranked[:k])
                times["select_ms"] += (perf_counter() - t_sel1) * 1000.0
                t_sn0 = perf_counter()
                groups = [windows[i : i + 4] for i in range(0, len(windows), 4)]
                local = []
                sniper_det = pipe.detector(spec.crop_model, CANVAS_SIZE)
                for g in groups:
                    local.extend(_sniper_one_canvas(pipe, sniper_det, pixels, g, settings))
                pipe.sync()
                times["pack_and_sniper_gpu_ms"] = (perf_counter() - t_sn0) * 1000.0 if windows else 0.0
                t_f0 = perf_counter()
                if is_hier:
                    base = _nms_xyxy(base, iou_thr=0.55, max_det=config.max_det)
                method = "NMS" if spec.fusion == "NMS" else "CTCF_Refine_v2"
                dets = fuse(method, base, local, windows, (h, w), len(windows), config)
                times["fusion_ms"] = (perf_counter() - t_f0) * 1000.0

            pipe.sync()
            total_ms = (perf_counter() - t0) * 1000.0
            read_ms = (t_read1 - t_read0) * 1000.0
            alloc_mib = torch.cuda.max_memory_allocated(device) / MIB
            resv_mib = torch.cuda.max_memory_reserved(device) / MIB
            rss_cur, rss_peak = host_rss_mib()

            veh_dets = remap_vehicles(dets)
            preds.append(veh_dets)
            cov_hits, cov_tot = _target_window_coverage(item["boxes"], windows)
            per_image_rows.append({
                "method": spec.name,
                "file_name": item["file_name"],
                "width": w,
                "height": h,
                "max_side": max(w, h),
                "vehicles_gt": item["vehicles"],
                "tiny_gt": item["tiny_vehicles"],
                "windows": len(windows),
                "pixel_frac": round(_area_fraction_covered(windows, w, h), 4),
                "tiny_cov_hits": cov_hits,
                "tiny_cov_total": cov_tot,
                "veh_dets_work": sum(1 for d in veh_dets if d["confidence"] >= SCORE_THRESHOLD),
                "read_ms": round(read_ms, 3),
                "compute_total_ms": round(total_ms, 3),
                "e2e_with_read_ms": round(read_ms + total_ms, 3),
                **{k: round(v, 3) for k, v in times.items()},
                "alloc_mib": round(alloc_mib, 2),
                "reserved_mib": round(resv_mib, 2),
                "host_rss_mib": round(rss_cur, 1),
                "host_rss_peak_mib": round(rss_peak, 1),
            })
            del pixels

        free_b, total_b = torch.cuda.mem_get_info(device)
        conn.send({
            "status": "ok",
            "per_image": per_image_rows,
            "preds": preds,
            "device_used_mib": round((total_b - free_b) / MIB, 2),
        })
    except Exception:
        conn.send({"status": "error", "error": traceback.format_exc()})
    finally:
        conn.close()


def _sniper_one_canvas(pipe: StaticPipeline, sniper_det, pixels, windows, settings):
    from map_yolo.canvas_packing import CanvasSlot, unpack_canvas_detections
    from study_route_b_priors_and_packing import TILES

    side, gutter = TILES[ROUTE.mode], settings["gutter_px"]
    tiles = np.full((1, 4, side, side, 3), 114, dtype=np.uint8)
    layout = []
    for i, win in enumerate(windows):
        x1, y1, x2, y2 = win
        crop = pixels[y1:y2, x1:x2]
        interp = cv2.INTER_AREA if max(crop.shape[:2]) > side else cv2.INTER_LINEAR
        tiles[0, i] = cv2.resize(crop, (side, side), interpolation=interp)
        top, left = (i // 2) * (side + gutter), (i % 2) * (side + gutter)
        layout.append(CanvasSlot((left, top, left + side, top + side), win, side / (x2 - x1), side / (y2 - y1), i))
    src = torch.from_numpy(tiles).to(pipe.device)
    canvas = torch.full((1, CANVAS_SIZE, CANVAS_SIZE, 3), 114, device=pipe.device, dtype=torch.uint8)
    for i in range(4):
        top, left = (i // 2) * (side + gutter), (i % 2) * (side + gutter)
        canvas[:, top : top + side, left : left + side] = src[:, i]
    raw = pipe.forward(sniper_det, pipe.fp16(canvas))
    rows, _ = pipe.decode_batch(sniper_det, raw, [(CANVAS_SIZE, CANVAS_SIZE)], cap=settings["canvas_cap"])[0]
    slots = unpack_canvas_detections(rows, layout, gutter_tol_px=settings["gutter_tol_px"])
    return [slot[: settings["window_cap"]] for slot in slots]


def summarize_stratum(name: str, subset_idx: list[int], cohort, per_image, preds, vram_budget_mib: float = 512.0):
    if not subset_idx:
        return None
    sub_preds = [preds[i] for i in subset_idx]
    sub_gt = [cohort[i]["boxes"] for i in subset_idx]
    sub_rows = [per_image[i] for i in subset_idx]
    q = evaluate_vehicles(sub_preds, sub_gt)
    comp = [r["compute_total_ms"] for r in sub_rows]
    e2e = [r["e2e_with_read_ms"] for r in sub_rows]
    resv = [r["reserved_mib"] for r in sub_rows]
    alloc = [r["alloc_mib"] for r in sub_rows]
    cov_h = sum(r["tiny_cov_hits"] for r in sub_rows)
    cov_t = sum(r["tiny_cov_total"] for r in sub_rows)
    return {
        "stratum": name,
        "images": len(subset_idx),
        "empty_images": sum(1 for i in subset_idx if cohort[i]["vehicles"] == 0),
        "vehicles_gt": sum(cohort[i]["vehicles"] for i in subset_idx),
        "tiny_gt": sum(cohort[i]["tiny_vehicles"] for i in subset_idx),
        "all_ap50_95": q["all_ap50_95"],
        "all_ap50": q["all_ap50"],
        "tiny_ap50_95": q["tiny_ap50_95"],
        "tiny_ap50": q["tiny_ap50"],
        "tiny_recall": q["tiny_recall"],
        "tiny_fp_per_image": q["tiny_fp_per_image"],
        "all_fp_per_image": q["all_fp_per_image"],
        "mean_windows": float(np.mean([r["windows"] for r in sub_rows])),
        "mean_pixel_frac": float(np.mean([r["pixel_frac"] for r in sub_rows])),
        "tiny_coverage": cov_h / max(1, cov_t),
        "compute_median_ms": float(np.median(comp)),
        "compute_p90_ms": float(np.percentile(comp, 90)),
        "e2e_median_ms": float(np.median(e2e)),
        "e2e_p90_ms": float(np.percentile(e2e, 90)),
        "peak_alloc_mib": float(max(alloc)),
        "peak_reserved_mib": float(max(resv)),
        "vram_over_512_rate": float(np.mean([v > vram_budget_mib for v in resv])),
        "peak_host_rss_mib": float(max(r["host_rss_peak_mib"] for r in sub_rows)),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--min-side", type=int, default=2048)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-images", type=int, default=0, help="Optional cap for smoke testing")
    args = p.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock, digest, configs, _ = _validate_freeze()
    frozen = lock["settings"]
    settings = dict(
        frozen,
        device=args.device,
        half=True,
        crop_side=640,
        weights=dict(frozen["weights"], **{V1: frozen["weights"]["SniperNWD"], P234: str(P234_WEIGHTS)}),
    )
    initial = configs[ROUTE.name]
    tau_4 = initial.tau_by_budget[4]
    initial = replace(initial, tau_by_budget=dict.fromkeys(range(25), tau_4))
    old_cfg = replace(initial, confirm_protected=False, protect_match_order=True)
    confirm_cfg = replace(initial, confirm_protected=True, protect_match_order=True)
    policy = load_policies(FROZEN_POLICIES)[0.05]

    cohort = load_native_dota_cohort(DOTA_ROOT, min_side=args.min_side, include_empty=True)
    if args.max_images > 0:
        cohort = cohort[: args.max_images]
    print(f"Loaded {len(cohort)} native DOTA-v1.0 images (max_side >= {args.min_side}, "
          f"with_vehicles={sum(1 for x in cohort if x['vehicles']>0)}, "
          f"vehicles={sum(x['vehicles'] for x in cohort)}, tiny={sum(x['tiny_vehicles'] for x in cohort)})", flush=True)

    # Define strata indices
    strata = {
        "all_ge2048": list(range(len(cohort))),
        "veh_only_ge2048": [i for i, x in enumerate(cohort) if x["vehicles"] > 0],
        "stratum_2048_4095": [i for i, x in enumerate(cohort) if 2048 <= x["max_side"] < 4096],
        "stratum_ge4000_all": [i for i, x in enumerate(cohort) if x["max_side"] >= 4000],
        "stratum_ge4000_veh": [i for i, x in enumerate(cohort) if x["max_side"] >= 4000 and x["vehicles"] > 0],
        "stratum_ge6000_all": [i for i, x in enumerate(cohort) if x["max_side"] >= 6000],
        "stratum_ge6000_veh": [i for i, x in enumerate(cohort) if x["max_side"] >= 6000 and x["vehicles"] > 0],
        "empty_scenes_ge2048": [i for i, x in enumerate(cohort) if x["vehicles"] == 0],
    }

    summary_rows = []
    all_per_image = []
    ctx = mp.get_context("spawn")

    for spec in NATIVE_SPECS:
        print(f"\n>>> Running isolated worker: {spec.name}", flush=True)
        cfg = confirm_cfg if spec.fusion == "CTCF-Confirm" else old_cfg
        local_budget = max(4, (spec.budget + 1) // 2) if spec.mode == "px_hier" else max(4, spec.budget)
        run_settings = dict(settings, budget=local_budget)
        rx, tx = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_worker, args=(tx, cohort, spec, run_settings, cfg, policy.tau_c2))
        proc.start()
        tx.close()
        res = rx.recv()
        rx.close()
        proc.join()
        if proc.exitcode != 0 or res.get("status") != "ok":
            print(f"  FAILED {spec.name}: {res}", flush=True)
            continue

        per_img = res["per_image"]
        preds = res["preds"]
        all_per_image.extend(per_img)
        for sname, idxs in strata.items():
            srow = summarize_stratum(sname, idxs, cohort, per_img, preds)
            if srow is not None:
                srow["method"] = spec.name
                srow["device_used_mib"] = res["device_used_mib"]
                summary_rows.append(srow)
                if sname in ("all_ge2048", "stratum_ge4000_all", "stratum_ge6000_all"):
                    print(
                        f"  [{sname:18s}] AllAP={srow['all_ap50_95']*100:5.2f} | TinyAP={srow['tiny_ap50_95']*100:5.2f} | "
                        f"TinyR={srow['tiny_recall']*100:5.2f} | TinyFP={srow['tiny_fp_per_image']:4.2f} | "
                        f"K={srow['mean_windows']:4.1f} | Med/P90={srow['compute_median_ms']:5.1f}/{srow['compute_p90_ms']:5.1f} ms | "
                        f"VRAM={srow['peak_alloc_mib']:5.1f}/{srow['peak_reserved_mib']:5.1f} MiB",
                        flush=True,
                    )

        # Incremental checkpoint save
        with (OUT_DIR / "native_dota_summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary_rows[0]))
            w.writeheader()
            w.writerows(summary_rows)
        with (OUT_DIR / "native_dota_per_image.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(all_per_image[0]))
            w.writeheader()
            w.writerows(all_per_image)

    (OUT_DIR / "native_dota_summary.json").write_text(json.dumps(summary_rows, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved Native DOTA equal-VRAM benchmark to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
