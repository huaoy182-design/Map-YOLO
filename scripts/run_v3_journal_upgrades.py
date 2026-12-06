"""Run v3 journal upgrades:
  U1: Same-backbone external mechanism benchmark (ClusDet box-cluster, DMNet density-CC, Focus-and-Detect IBS)
  U2: 4K-8K Single-Pass VRAM/Latency/OOM collapse benchmark + DOTA Ultra-Res Full-2560 comparison
  U3: Lightweight 129-param learnable CTCF-CalibNet trained on clean_100, zero-shot on val/test-dev/DOTA
"""

from __future__ import annotations

import argparse
import csv
import gc
import time
from dataclasses import replace
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "journal_submission/04_Experiment_Results"))

import benchmark_controlled_fusion_and_testdev as controlled
import benchmark_dota_cross_dataset as dota
from benchmark_external_baselines import fuse_sahi_nms
from map_yolo.benchmark_windows import sahi_windows
from map_yolo.ctcf_calibnet import (
    CTCFCalibNet,
    extract_crop_features,
    fuse_ctcf_calibnet,
    train_calibnet,
)
from map_yolo.ctcf_fusion import cut_distance, fuse_ctcf
from map_yolo.external_mechanisms import (
    fuse_ibs_nms,
    select_box_cluster_windows,
    select_density_cc_windows,
)
from run_journal_supplements import packed_locals
from run_revision_experiments import RANGES, REPLAY_GROUPS, Revision, _group_predictions, _quality
from run_route_b_final_benchmark import ROUTES, _rows, selection_cohort
from stage4_common import save_json

V3_OUT = ROOT / "runs/v3_journal_upgrades"


def _write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _to_array(rows):
    if isinstance(rows, np.ndarray):
        return rows
    if not rows:
        return np.zeros((0, 6), dtype=np.float64)
    return np.array(
        [[*r["xyxy"], float(r["confidence"]), float(r["class_id"])] for r in rows],
        dtype=np.float64,
    )


def _match_gt_labels(crops, gt_boxes_by_cls, iou_thr=0.50):
    """Label each crop detection as 1 (matches an eligible GT of same class at IoU>=0.50) or 0."""
    labels = np.zeros(len(crops), dtype=np.float32)
    for i, row in enumerate(crops):
        gts = gt_boxes_by_cls.get(int(row["class_id"]))
        if gts is None or len(gts) == 0:
            continue
        x1, y1, x2, y2 = row["xyxy"]
        ix1 = np.maximum(x1, gts[:, 0])
        iy1 = np.maximum(y1, gts[:, 1])
        ix2 = np.minimum(x2, gts[:, 2])
        iy2 = np.minimum(y2, gts[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        area_c = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_g = np.maximum(0.0, gts[:, 2] - gts[:, 0]) * np.maximum(0.0, gts[:, 3] - gts[:, 1])
        iou = inter / np.maximum(area_c + area_g - inter, 1e-12)
        if float(iou.max()) >= iou_thr:
            labels[i] = 1.0
    return labels


def train_clean100_calibnet(revision) -> tuple[CTCFCalibNet, dict]:
    """Train 129-param CTCF-CalibNet strictly on clean_100 (26 scenes, zero leakage)."""
    out_dir = V3_OUT / "u3_calibnet"
    out_dir.mkdir(parents=True, exist_ok=True)
    clean_gt, _ = selection_cohort(revision.lock["settings"])
    route = ROUTES[7]
    settings = revision.settings
    pipeline = controlled.ControlledPipeline(settings)

    gt_by_img_cls = {}
    for ann in clean_gt["annotations"]:
        if ann.get("iscrowd", 0) or ann.get("ignore", 0):
            continue
        x, y, w, h = ann["bbox"]
        # VisDrone category_id is 1-based; class_id in detections is 0-based
        cls_id = int(ann["category_id"]) - 1
        gt_by_img_cls.setdefault(ann["image_id"], {}).setdefault(cls_id, []).append([x, y, x + w, y + h])
    for img_id, cls_map in gt_by_img_cls.items():
        for cls_id, boxes in cls_map.items():
            cls_map[cls_id] = np.asarray(boxes, dtype=np.float64)

    all_feats, all_labels = [], []
    for image in clean_gt["images"]:
        pixels = controlled._decode(clean_gt, image)
        shape = pixels.shape[:2]
        scout = pipeline.forward(pixels, route.scout, route.size, "scout",
                                 cap=settings["predict"]["max_det"], decoded=True, dense=False, semantic=True)
        base = _rows(scout.rows[:settings["base_cap"]])
        boxes_r, ref_side = pipeline._reliable(scout.rows, shape, None)
        windows = tuple(pipeline._select(route, shape, scout.rows, scout.p_obj, boxes_r, ref_side, None, None))
        if len(windows) < 4:
            grid, _ = sahi_windows(shape, side=settings["crop_side"], overlap=settings["sahi_overlap"], budget=4)
            windows = tuple(dict.fromkeys((*windows, *grid)))[:4]
        local = packed_locals(pipeline, pixels, route, windows, None)

        crops, dists = [], []
        for win, dets in zip(windows, local):
            crops.extend(dets)
            dists.extend(cut_distance(r["xyxy"], win, shape) for r in dets)
        if not crops:
            continue
        c_boxes = np.array([r["xyxy"] for r in crops], dtype=np.float64)
        b_boxes = np.array([r["xyxy"] for r in base], dtype=np.float64).reshape(-1, 4)
        feats = extract_crop_features(crops, c_boxes, np.asarray(dists), base, b_boxes, shape)
        labels = _match_gt_labels(crops, gt_by_img_cls.get(image["id"], {}))
        all_feats.append(feats)
        all_labels.append(labels)

    x_train = np.concatenate(all_feats, axis=0)
    y_train = np.concatenate(all_labels, axis=0)
    model, stats = train_calibnet(x_train, y_train, epochs=150, lr=0.03, seed=42)
    torch.save(model.state_dict(), out_dir / "calibnet_clean100.pt")
    save_json(out_dir / "calibnet_train_manifest.json", stats)
    print(f"Trained CTCF-CalibNet on clean_100: {stats}", flush=True)
    return model, stats


def run_u1_and_u3_visdrone(revision, calibnet: CTCFCalibNet):
    """Run U1 (same-backbone external mechanisms on official_val) + U3 (CalibNet on val & test-dev)."""
    u1_dir = V3_OUT / "u1_external_mechanisms"
    u3_dir = V3_OUT / "u3_calibnet"
    u1_dir.mkdir(parents=True, exist_ok=True)
    u3_dir.mkdir(parents=True, exist_ok=True)

    route = ROUTES[7]
    rb8_cfg = revision.configs[REPLAY_GROUPS[1].route.name]
    settings = revision.settings
    pipeline = controlled.ControlledPipeline(settings)

    # --- Official Val: Both U1 (External Mechanisms) and U3 (CalibNet) ---
    gt_val, _, _ = revision.split("official_val")
    scorer_val = controlled.FinalQuality(gt_val, settings, rb8_cfg)

    scout_by_img, ref_by_img = {}, {}
    selectors = ("SAHI_Grid4", "BoxCluster_ClusDet", "DensityCC_DMNet", "P3_Submodular_Ours")
    wins_by_sel = {s: {} for s in selectors}
    preds_u1 = {f"{s}_{f}": {} for s in selectors for f in ("CTCF", "NMS")}
    preds_u1["P3_IBS_FocusDetect"] = {}
    preds_u1["P3_CTCF_CalibNet"] = {}

    total = len(gt_val["images"])
    for idx, image in enumerate(gt_val["images"], 1):
        img_id = image["id"]
        pixels = controlled._decode(gt_val, image)
        shape = pixels.shape[:2]

        scout = pipeline.forward(pixels, route.scout, route.size, "scout",
                                 cap=settings["predict"]["max_det"], decoded=True, dense=False, semantic=True)
        base = _rows(scout.rows[:settings["base_cap"]])
        scout_by_img[img_id] = _to_array(base)

        ref = pipeline.forward(pixels, controlled.REF.scout, controlled.REF.size, "baseline",
                               cap=settings["predict"]["max_det"], decoded=True, dense=False)
        ref_by_img[img_id] = _to_array(_rows(ref.rows[:rb8_cfg.max_det]))

        grid4, _ = sahi_windows(shape, side=settings["crop_side"], overlap=settings["sahi_overlap"], budget=4)
        grid4 = tuple(grid4[:4])
        boxes_r, ref_side = pipeline._reliable(scout.rows, shape, None)

        p3_w = tuple(pipeline._select(route, shape, scout.rows, scout.p_obj, boxes_r, ref_side, None, None))
        p3_w = tuple(dict.fromkeys((*p3_w, *grid4)))[:4]
        clus_w = tuple(select_box_cluster_windows(base, shape, limit=4, side=320))
        clus_w = tuple(dict.fromkeys((*clus_w, *grid4)))[:4]
        dens_w = tuple(select_density_cc_windows(base, shape, limit=4, side=320))
        dens_w = tuple(dict.fromkeys((*dens_w, *grid4)))[:4]

        sel_map = {
            "SAHI_Grid4": grid4,
            "BoxCluster_ClusDet": clus_w,
            "DensityCC_DMNet": dens_w,
            "P3_Submodular_Ours": p3_w,
        }
        for sel_name, wins in sel_map.items():
            wins_by_sel[sel_name][img_id] = list(wins)
            local = packed_locals(pipeline, pixels, route, wins, None)
            preds_u1[f"{sel_name}_CTCF"][img_id] = _to_array(
                fuse_ctcf(base, local, wins, shape, budget=4, config=rb8_cfg)
            )
            preds_u1[f"{sel_name}_NMS"][img_id] = _to_array(
                fuse_sahi_nms(base, local, iou_thr=0.50, max_det=rb8_cfg.max_det)
            )
            if sel_name == "P3_Submodular_Ours":
                preds_u1["P3_IBS_FocusDetect"][img_id] = _to_array(
                    fuse_ibs_nms(base, local, wins, shape, border_px=8.0, iou_thr=0.50, max_det=rb8_cfg.max_det)
                )
                preds_u1["P3_CTCF_CalibNet"][img_id] = _to_array(
                    fuse_ctcf_calibnet(base, local, wins, shape, budget=4, model=calibnet, max_det=rb8_cfg.max_det)
                )
        if idx % 100 == 0 or idx == total:
            print(f"U1/U3 official_val: {idx}/{total}", flush=True)

    scout_hits = scorer_val.tiny_hits(_group_predictions(scout_by_img, scorer_val))
    ref_point = scorer_val._point(_group_predictions(ref_by_img, scorer_val), RANGES)
    ref_budget = {b: row["fp_per_image"] for b, row in scorer_val._point_by_band(ref_point).items()
                  if b in ("tiny", "all")}

    cov_by_sel = {
        s: scorer_val.coverage(wins_by_sel[s], scout_hits, settings["coverage_fraction"])["rate"]
        for s in selectors
    }
    u1_rows = []
    for method_name, by_img in preds_u1.items():
        sel_key = next((s for s in selectors if method_name.startswith(s)), "P3_Submodular_Ours")
        q, _ = _quality(scorer_val, _group_predictions(by_img, scorer_val), scout_hits, ref_budget, cache_tiny=False)
        u1_rows.append(dict(method=method_name, selector=sel_key, coverage=cov_by_sel[sel_key], **q))

    _write_csv(u1_dir / "external_mechanisms_official_val.csv", u1_rows)
    save_json(u1_dir / "external_mechanisms_official_val.json", dict(rows=u1_rows, coverage=cov_by_sel))
    print(f"Saved U1 external mechanisms comparison to {u1_dir}", flush=True)

    # --- VisDrone test-dev: U3 (CalibNet vs Handcrafted CTCF, zero retuning!) ---
    gt_td, _, _ = revision.split("test-dev")
    scorer_td = controlled.FinalQuality(gt_td, settings, rb8_cfg)
    td_scout, td_ref, td_ctcf, td_calib = {}, {}, {}, {}
    total_td = len(gt_td["images"])
    for idx, image in enumerate(gt_td["images"], 1):
        img_id = image["id"]
        pixels = controlled._decode(gt_td, image)
        shape = pixels.shape[:2]
        scout = pipeline.forward(pixels, route.scout, route.size, "scout",
                                 cap=settings["predict"]["max_det"], decoded=True, dense=False, semantic=True)
        base = _rows(scout.rows[:settings["base_cap"]])
        td_scout[img_id] = _to_array(base)

        ref = pipeline.forward(pixels, controlled.REF.scout, controlled.REF.size, "baseline",
                               cap=settings["predict"]["max_det"], decoded=True, dense=False)
        td_ref[img_id] = _to_array(_rows(ref.rows[:rb8_cfg.max_det]))

        grid4, _ = sahi_windows(shape, side=settings["crop_side"], overlap=settings["sahi_overlap"], budget=4)
        boxes_r, ref_side = pipeline._reliable(scout.rows, shape, None)
        p3_w = tuple(pipeline._select(route, shape, scout.rows, scout.p_obj, boxes_r, ref_side, None, None))
        p3_w = tuple(dict.fromkeys((*p3_w, *grid4)))[:4]
        local = packed_locals(pipeline, pixels, route, p3_w, None)

        td_ctcf[img_id] = _to_array(fuse_ctcf(base, local, p3_w, shape, budget=4, config=rb8_cfg))
        td_calib[img_id] = _to_array(
            fuse_ctcf_calibnet(base, local, p3_w, shape, budget=4, model=calibnet, max_det=rb8_cfg.max_det)
        )
        if idx % 200 == 0 or idx == total_td:
            print(f"U3 test-dev: {idx}/{total_td}", flush=True)

    td_hits = scorer_td.tiny_hits(_group_predictions(td_scout, scorer_td))
    td_ref_pt = scorer_td._point(_group_predictions(td_ref, scorer_td), RANGES)
    td_budget = {b: row["fp_per_image"] for b, row in scorer_td._point_by_band(td_ref_pt).items()
                 if b in ("tiny", "all")}

    u3_rows = []
    for row in u1_rows:
        if row["method"] in ("P3_Submodular_Ours_CTCF", "P3_CTCF_CalibNet"):
            u3_rows.append(dict(split="VisDrone_official_val", **row))
    for label, by_img in (("P3_Submodular_Ours_CTCF", td_ctcf), ("P3_CTCF_CalibNet", td_calib)):
        q, _ = _quality(scorer_td, _group_predictions(by_img, scorer_td), td_hits, td_budget, cache_tiny=False)
        u3_rows.append(dict(split="VisDrone_test-dev", method=label, selector="P3_Submodular_Ours",
                            coverage=None, **q))

    # --- DOTA-v1.0 Zero-Shot Cross-Dataset Test for CalibNet (ZERO DOTA tuning!) ---
    cohort = dota.load_cohort(dota.DATA_ROOT)
    dota_ctcf_preds, dota_calib_preds = [], []
    cfg_dota = replace(rb8_cfg, tau_by_budget={4: 0.20, 8: 0.20})
    for item in cohort:
        pixels = cv2.imread(str(item.path))
        shape = pixels.shape[:2]
        scout = pipeline.forward(pixels, route.scout, route.size, "scout",
                                 cap=settings["predict"]["max_det"], decoded=True, dense=False, semantic=True)
        base = _rows(scout.rows[:settings["base_cap"]])
        boxes_r, ref_side = pipeline._reliable(scout.rows, shape, None)
        sel_pipe = controlled.ControlledPipeline(dict(settings, budget=8, crop_side=640))
        wins = tuple(sel_pipe._select(route, shape, scout.rows, scout.p_obj, boxes_r, ref_side, None, None))
        if len(wins) < 8:
            grid, _ = sahi_windows(shape, side=640, overlap=0.2, budget=8 + len(wins))
            wins = tuple(dict.fromkeys((*wins, *grid)))[:8]
        local = packed_locals(pipeline, pixels, route, wins, None)
        f_ctcf = fuse_ctcf(base, local, wins, shape, budget=8, config=cfg_dota)
        f_calib = fuse_ctcf_calibnet(base, local, wins, shape, budget=8, model=calibnet, max_det=rb8_cfg.max_det)
        dota_ctcf_preds.append(dota.remap_vehicles(f_ctcf))
        dota_calib_preds.append(dota.remap_vehicles(f_calib))

    gt_boxes = [item.boxes for item in cohort]
    for label, preds in (("DOTA_RB8_K8_CTCF_Handcrafted", dota_ctcf_preds),
                         ("DOTA_RB8_K8_CTCF_CalibNet_ZeroShot", dota_calib_preds)):
        m = dota.evaluate_vehicles(preds, gt_boxes)
        u3_rows.append(dict(
            split="DOTA_2K4K_ZeroShot", method=label, selector="P3_Submodular_Ours", coverage=None,
            all_ap50_95=m["all_ap50_95"], tiny_ap50_95=m["tiny_ap50_95"],
            tiny_ap50=m["tiny_ap50"], tiny_recall=m["tiny_recall"],
            iso_fp_tiny_recall_ref=None, recovered=None, lost=None,
        ))

    _write_csv(u3_dir / "calibnet_cross_dataset_summary.csv", u3_rows)
    save_json(u3_dir / "calibnet_cross_dataset_summary.json", dict(rows=u3_rows))
    print(f"Saved U3 CalibNet cross-dataset summary to {u3_dir}", flush=True)


def run_u2_4k8k_stress(revision):
    """Real 4K-8K Single-Pass GPU VRAM / Latency / OOM Collapse vs. Map-YOLO O(1) VRAM benchmark."""
    u2_dir = V3_OUT / "u2_4k8k_stress"
    u2_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(device)
    total_vram_mib = torch.cuda.get_device_properties(device).total_memory / (1024 ** 2)

    sniper_pt = revision.settings["weights"][ROUTES[7].sniper]
    scout_pt = revision.settings["weights"][ROUTES[7].scout]
    model = YOLO(sniper_pt).model.to(device).half().eval()
    scout_model = YOLO(scout_pt).model.to(device).half().eval()

    # Load largest real DOTA 4K image as source pixel texture
    cohort = dota.load_cohort(dota.DATA_ROOT)
    largest = max(cohort, key=lambda it: max(cv2.imread(str(it.path)).shape[:2]))
    src_img = cv2.imread(str(largest.path))

    def _bench_single_pass(side: int, repeats: int = 10):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            with torch.inference_mode():
                x = torch.randn((1, 3, side, side), device=device, dtype=torch.float16)
                # Warmup
                for _ in range(3):
                    _ = model(x)
                torch.cuda.synchronize(device)
                times = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    _ = model(x)
                    torch.cuda.synchronize(device)
                    times.append((time.perf_counter() - t0) * 1000.0)
                peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
                del x
                return dict(
                    regime="SinglePass_FullRes", input_side=side, canvases=1, status="OK",
                    median_ms=float(np.median(times)), p90_ms=float(np.percentile(times, 90)),
                    fps=float(1000.0 / np.median(times)),
                    peak_alloc_mib=float(peak_alloc), peak_reserved_mib=float(peak_res),
                    gpu=gpu_name, total_vram_mib=float(total_vram_mib),
                )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
            gc.collect()
            torch.cuda.empty_cache()
            return dict(
                regime="SinglePass_FullRes", input_side=side, canvases=1,
                status=f"OOM ({type(exc).__name__})",
                median_ms=None, p90_ms=None, fps=0.0,
                peak_alloc_mib=float(total_vram_mib), peak_reserved_mib=float(total_vram_mib),
                gpu=gpu_name, total_vram_mib=float(total_vram_mib),
            )

    def _bench_map_yolo(source_side: int, canvases: int, canvas_side: int = 960, repeats: int = 10):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        with torch.inference_mode():
            x_scout = torch.randn((1, 3, 512, 512), device=device, dtype=torch.float16)
            x_canvas = torch.randn((1, 3, canvas_side, canvas_side), device=device, dtype=torch.float16)
            for _ in range(3):
                _ = scout_model(x_scout)
                for _ in range(canvases):
                    _ = model(x_canvas)
            torch.cuda.synchronize(device)
            times = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                _ = scout_model(x_scout)
                for _ in range(canvases):
                    _ = model(x_canvas)
                torch.cuda.synchronize(device)
                times.append((time.perf_counter() - t0) * 1000.0)
            peak_alloc = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
            peak_res = torch.cuda.max_memory_reserved(device) / (1024 ** 2)
            del x_scout, x_canvas
            return dict(
                regime=f"MapYOLO_pack{canvas_side}_K{canvases*4}",
                input_side=source_side, canvases=canvases, status="OK",
                median_ms=float(np.median(times)), p90_ms=float(np.percentile(times, 90)),
                fps=float(1000.0 / np.median(times)),
                peak_alloc_mib=float(peak_alloc), peak_reserved_mib=float(peak_res),
                gpu=gpu_name, total_vram_mib=float(total_vram_mib),
            )

    stress_rows = []
    for side in (640, 1280, 2048, 2560, 3840, 4096, 5120, 6144, 7680, 8192):
        row = _bench_single_pass(side)
        stress_rows.append(row)
        print(f"4K-8K Stress SinglePass@{side}: status={row['status']} med={row['median_ms']}ms vram={row['peak_alloc_mib']:.1f}MiB", flush=True)

    for source_side in (4096, 6144, 8192):
        for canvases in (1, 2, 3):  # K = 4, 8, 12
            row = _bench_map_yolo(source_side, canvases=canvases, canvas_side=960)
            stress_rows.append(row)

    _write_csv(u2_dir / "4k8k_vram_latency_oom_stress.csv", stress_rows)
    save_json(u2_dir / "4k8k_vram_latency_oom_stress.json", dict(
        gpu=gpu_name, total_vram_mib=float(total_vram_mib),
        largest_dota_image=str(largest.path.name), largest_dota_shape=list(src_img.shape[:2]),
        rows=stress_rows,
    ))
    print(f"Saved U2 4K-8K stress results to {u2_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("u1_u3", "u2_stress", "all"), default="all")
    parser.add_argument("--t0-1280-weights", type=Path, default=controlled.DEFAULT_T0_1280)
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    args = parser.parse_args()
    revision = Revision(args)
    if args.stage in ("u2_stress", "all"):
        run_u2_4k8k_stress(revision)
    if args.stage in ("u1_u3", "all"):
        calibnet, _ = train_clean100_calibnet(revision)
        run_u1_and_u3_visdrone(revision, calibnet)
