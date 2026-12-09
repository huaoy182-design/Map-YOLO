"""PX Section 4.3 Second-Detector Generalization (YOLO26s) on VisDrone official_val.

1. Trains a clean YOLO26s (19.5 MB, ~9.5M params vs YOLO26n 2.4M params) detector for 15 epochs
   on the frozen VisDrone Stage-4 train_pool (4,306 imgs) at 640 px (using the exact same Stage-4
   dataset.yaml, strictly disjoint from official_val and test-dev).
2. Evaluates PX selective reinspection (Scout-512 + 4x640 packed 960 canvas, same-detector YOLO26s)
   comparing Base, Standard NMS, WBF, Old CTCF, Confirm CTCF, Old+Soft Refine, Confirm+Soft Refine
   on VisDrone official_val (548 imgs), verifying that Protected CTCF's zero-loss guarantee and
   Confirm x Refine v2 behavior generalize beyond YOLO26n!
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "revision/shared/scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import torch
from ultralytics import YOLO

from benchmark_controlled_fusion_and_testdev import _decode
from benchmark_external_baselines import fuse_sahi_nms, fuse_sahi_wbf
from eval_v2_unified_system import ROUTE, UnifiedPipeline, fuse
from load_px_ds_official_val import load_official_val
from map_yolo.benchmark_windows import sahi_windows
from run_route_b_final_benchmark import FinalQuality, FrameCache, _rows, _validate_freeze
from train_route3_fovea_p2 import DATASET, checksum

OUT_DIR = ROOT / "revision/PX/results/second_detector_yolo26s"
TRAIN_DIR = ROOT / "revision/PX/runs/yolo26s_visdrone_640"
BASE_YOLO26S = ROOT / "weights/yolo26s.pt"


def train_yolo26s(epochs: int, device: str, batch: int):
    last_pt = TRAIN_DIR / "weights/last.pt"
    if last_pt.is_file():
        print(f"Found existing YOLO26s checkpoint: {last_pt}", flush=True)
        return last_pt
    TRAIN_DIR.parent.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(BASE_YOLO26S))
    model.train(
        data=str(DATASET),
        epochs=epochs,
        imgsz=640,
        batch=batch,
        device=device,
        workers=4,
        seed=42,
        project=str(TRAIN_DIR.parent),
        name=TRAIN_DIR.name,
        exist_ok=True,
        verbose=True,
        amp=True,
        plots=False,
        save=True,
        val=True,
    )
    assert last_pt.is_file(), f"Expected checkpoint at {last_pt}"
    return last_pt


@torch.inference_mode()
def evaluate_yolo26s_px(weights_path: Path, device: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lock, _, configs, cohort = _validate_freeze()
    gt = load_official_val(cohort)
    frozen = lock["settings"]
    settings = dict(
        frozen,
        device=device,
        half=False,
        budget=4,
        weights=dict(frozen["weights"], YOLO26s=str(weights_path)),
    )
    route_s = replace(ROUTE, scout="YOLO26s", sniper="YOLO26s")
    initial = configs[ROUTE.name]
    old_cfg = replace(initial, confirm_protected=False, protect_match_order=True)
    confirm_cfg = replace(initial, confirm_protected=True, protect_match_order=True)

    pipe = UnifiedPipeline(settings)
    scorer = FinalQuality(gt, settings, old_cfg)

    methods = ["Base_512", "NMS", "WBF", "Old_CTCF", "Confirm_CTCF", "Old_CTCF_Refine_v2", "Confirm_CTCF_Refine_v2"]
    preds = {m: {} for m in methods}
    scout_grouped = {}

    for i, im in enumerate(gt["images"], 1):
        eid = im["id"]
        pixels = _decode(gt, im)
        shape = pixels.shape[:2]
        raw, heatmap = pipe.infer_frame_input(
            pixels, "YOLO26s", ROUTE.size, "scout", None, None,
            cap=settings["predict"]["max_det"], semantic=True,
        )
        base = _rows(raw[:settings["base_cap"]])
        reliable, ref_side = pipe._reliable(raw, shape, None)
        windows = pipe._select(route_s, shape, raw, heatmap, reliable, ref_side, None, None)
        if len(windows) < 4:
            grid, _ = sahi_windows(shape, side=settings["crop_side"], overlap=settings["sahi_overlap"], budget=8)
            windows = list(dict.fromkeys((*windows, *grid)))[:4]
        windows = tuple(windows[:4])
        local = pipe.locals(pixels, "YOLO26s", windows)

        outs = {
            "Base_512": base,
            "NMS": fuse_sahi_nms(base, local, iou_thr=0.50, max_det=old_cfg.max_det),
            "WBF": fuse_sahi_wbf(base, local, windows=windows, max_det=old_cfg.max_det),
            "Old_CTCF": fuse("CTCF", base, local, windows, shape, 4, old_cfg),
            "Confirm_CTCF": fuse("CTCF", base, local, windows, shape, 4, confirm_cfg),
            "Old_CTCF_Refine_v2": fuse("CTCF_Refine_v2", base, local, windows, shape, 4, old_cfg),
            "Confirm_CTCF_Refine_v2": fuse("CTCF_Refine_v2", base, local, windows, shape, 4, confirm_cfg),
        }
        excluded = scorer.excluded_boxes(eid, FrameCache(shape, outs, {"scout": base}, {}, {}))
        scout_grouped.update(scorer.grouped(eid, base, excluded))
        for m, dets in outs.items():
            preds[m].update(scorer.grouped(eid, dets, excluded))
        if i % 100 == 0 or i == len(gt["images"]):
            print(f"  YOLO26s PX official_val {i}/{len(gt['images'])}", flush=True)

    scout_hits = scorer.tiny_hits(scout_grouped)
    weights_sha256 = checksum(weights_path)
    rows = []
    for m in methods:
        s = scorer.summary(preds[m], scout_hits)
        b = s["bands"]
        row = {
            "detector": "YOLO26s",
            "weights_sha256": weights_sha256,
            "split": "official_val",
            "method": m,
            "all_ap50_95": b["all"]["ap50_95"],
            "all_ap50": b["all"]["ap50"],
            "tiny_ap50_95": b["tiny"]["ap50_95"],
            "tiny_ap50": b["tiny"]["ap50"],
            "tiny_recall": b["tiny"]["recall"],
            "tiny_fp_per_image": b["tiny"]["fp_per_image"],
            "scout_tiny_matched": s["scout_tiny_matched"],
            "recovered": s["recovered"],
            "lost": s["lost"],
        }
        rows.append(row)
        print(
            f"  [YOLO26s] {m:24s} | AllAP={row['all_ap50_95']*100:5.2f} | TinyAP={row['tiny_ap50_95']*100:5.2f} | "
            f"TinyR={row['tiny_recall']*100:5.2f} | TinyFP={row['tiny_fp_per_image']:5.2f} | "
            f"Rec={row['recovered']:4d} | Lost={row['lost']:3d}",
            flush=True,
        )

    with (OUT_DIR / "yolo26s_px_official_val.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (OUT_DIR / "yolo26s_px_official_val.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved YOLO26s PX second-detector validation to {OUT_DIR}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    args = p.parse_args()
    ckpt = train_yolo26s(args.epochs, args.device, args.batch)
    evaluate_yolo26s_px(ckpt, f"cuda:{args.device}" if args.device.isdigit() else args.device)


if __name__ == "__main__":
    main()
