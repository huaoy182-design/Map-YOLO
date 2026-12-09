"""Evaluate ControlledDenseDetector & DualScaleSparseDetector on VisDrone splits with deployment-locked Iso-FP & bootstrap export."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import numpy as np
import torch

from benchmark_controlled_fusion_and_testdev import _decode
from eval_route1_ctcf_confirm_and_6k8k import load_clean
from eval_route3_dual_scale import gate_hits_256, load_ema_detector
from eval_route3_fovea_p2 import load_split, postprocess, score_predictions
from map_yolo.dual_scale_sparse import INFERENCE_BUDGETS, INPUT_SHAPE
from map_yolo.fovea_p2_train import letterbox
from run_route_b_final_benchmark import (
    FinalQuality,
    FrameCache,
    _fusion_config,
    _rows,
    _validate_freeze,
)
from train_dense_controlled import ControlledDenseDetector
from train_route3_fovea_p2 import T0_640, checksum


def load_dense_ema(ckpt_path: Path, device: torch.device) -> tuple[ControlledDenseDetector, tuple[int, int]]:
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    shape = tuple(state["settings"]["shape"])
    model = ControlledDenseDetector.from_checkpoint(T0_640, shape)
    model.load_state_dict(state["ema"], strict=True)
    return model.to(device=device, dtype=torch.float32).eval().fuse(), shape


def load_ds_ema_with_meta(ckpt_path: Path, budget: int, device: torch.device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    disjoint = bool(state.get("settings", {}).get("disjoint_global_p4", True))
    model = load_ema_detector(ckpt_path, budget, device)
    return model, disjoint


def _eval_deployment_threshold(scorer: FinalQuality, grouped: dict, locked_conf: float) -> dict:
    """Apply a fixed confidence threshold locked on clean_100 and measure actual recall & FP/img."""
    filtered = {
        k: [(sc, box) for sc, box in rows if sc >= locked_conf]
        for k, rows in grouped.items()
    }
    # Compute one-to-one tiny TP/FP at locked_conf using FinalQuality's exact COCO evaluator
    res = scorer.evaluate_threshold(filtered) if hasattr(scorer, "evaluate_threshold") else None
    if res is not None:
        return res
    # Manual exact COCO matching via scale_metrics._evaluate
    from contextlib import redirect_stdout
    from io import StringIO
    from map_yolo.scale_metrics import _evaluate, _object_matches
    from study_route_b_priors_and_packing import RANGES

    tiny_band = RANGES[1]
    with redirect_stdout(StringIO()):
        ev = _evaluate(scorer.truth, filtered, scorer.scales, [RANGES[0], tiny_band], [0.5], scorer.fusion.max_det, ap=False)
    matched = _object_matches(ev, RANGES[0], 0.5)
    tiny_tp = sum(1 for i in matched if i in scorer.tiny_ids)
    # Count tiny FPs across images at locked_conf
    tiny_fp = 0
    for eval_img in ev.evalImgs:
        if eval_img is None or eval_img["aRng"] != tiny_band:
            continue
        dt_m = eval_img["dtMatches"][0]
        dt_ig = eval_img["dtIgnore"][0]
        tiny_fp += int(np.count_nonzero((dt_m == 0) & (~dt_ig)))
    n_imgs = len(scorer.truth.imgs)
    n_tiny_gt = len(scorer.tiny_ids)
    return {
        "locked_conf": float(locked_conf),
        "deploy_tiny_recall": tiny_tp / max(1, n_tiny_gt),
        "deploy_tiny_fp_per_image": tiny_fp / max(1, n_imgs),
        "deploy_tiny_tp": int(tiny_tp),
        "deploy_tiny_fp": int(tiny_fp),
    }


def _export_scene_matches(scorer: FinalQuality, grouped: dict, gt: dict) -> dict:
    """Export per-scene (class_id, iou_idx) match arrays for exact 2,000-draw paired scene bootstrap."""
    from contextlib import redirect_stdout
    from io import StringIO
    from map_yolo.scale_metrics import COCO_IOUS, _evaluate
    from study_route_b_priors_and_packing import RANGES

    img_to_scene = {im["id"]: im["scene_id"] for im in gt["images"]}
    all_band, tiny_band = RANGES[0], RANGES[1]
    ious = COCO_IOUS
    with redirect_stdout(StringIO()):
        ev = _evaluate(scorer.truth, grouped, scorer.scales, [all_band, tiny_band], ious, scorer.fusion.max_det, ap=False)

    out = {"all": defaultdict(lambda: defaultdict(lambda: {"gt": 0, "scores": [], "tp": []})),
           "tiny": defaultdict(lambda: defaultdict(lambda: {"gt": 0, "scores": [], "tp": []}))}
    for ei in ev.evalImgs:
        if ei is None:
            continue
        band_key = "all" if ei["aRng"] == all_band else ("tiny" if ei["aRng"] == tiny_band else None)
        if band_key is None:
            continue
        sc_id = img_to_scene[ei["image_id"]]
        cid = int(ei["category_id"])
        gt_ig = np.asarray(ei["gtIgnore"], dtype=bool)
        n_gt = int(np.count_nonzero(~gt_ig))
        dt_scores = np.asarray(ei["dtScores"], dtype=np.float64)
        dt_m = np.asarray(ei["dtMatches"])
        dt_ig = np.asarray(ei["dtIgnore"], dtype=bool)
        for ti in range(len(ious)):
            key = f"{cid}_{ti}"
            slot = out[band_key][sc_id][key]
            slot["gt"] += n_gt
            if len(dt_scores):
                keep = ~dt_ig[ti]
                if keep.any():
                    slot["scores"].extend(dt_scores[keep].tolist())
                    slot["tp"].extend((dt_m[ti][keep] > 0).astype(int).tolist())
    # Convert defaultdicts
    return {
        b: {s: {k: v for k, v in kd.items()} for s, kd in sd.items()}
        for b, sd in out.items()
    }


@torch.inference_mode()
def evaluate_model_on_split(kind: str, model, input_shape, gt: dict, settings: dict, device: torch.device,
                            ref_budget: dict, rounded_budget: float, *, locked_conf: float | None = None,
                            export_scenes: bool = False, disjoint_global_p4: bool = True):
    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))
    grouped = defaultdict(list)
    gate_hits = 0
    for idx, im in enumerate(gt["images"], 1):
        pixels = _decode(gt, im)
        shape = pixels.shape[:2]
        boxed, gain, pad, _ = letterbox(pixels, input_shape)
        gains = (round(shape[0] * gain) / shape[0], round(shape[1] * gain) / shape[1])
        tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
        if kind == "ds":
            out = model(tensor, return_raw=True)
            if not disjoint_global_p4:
                out.drop_global_p4 = torch.zeros_like(out.drop_global_p4)
            dec = model.decode(out)
            gate_hits += gate_hits_256(scorer.tiny.get(im["id"], ()), out.tile_indices[0].tolist(), gains, pad)
        else:
            dec = model(tensor)
        rows = _rows(postprocess(dec, shape, gains, pad, settings["predict"], scorer.fusion.max_det))
        eid = im["id"]
        excluded = scorer.excluded_boxes(eid, FrameCache(shape, {"m": rows}, {}, {}, {}))
        grouped.update(scorer.grouped(eid, rows, excluded))
        if idx % 200 == 0 or idx == len(gt["images"]):
            print(f"    {idx}/{len(gt['images'])}", flush=True)

    q = score_predictions(scorer, grouped, ref_budget, rounded_budget)
    if kind == "ds":
        elig = len(scorer.tiny_ids)
        q["gate_tile_hits"] = gate_hits
        q["gate_tile_eligible"] = elig
        q["gate_tile_recall"] = gate_hits / max(1, elig)
    if locked_conf is not None:
        q.update(_eval_deployment_threshold(scorer, grouped, locked_conf))
    scenes = _export_scene_matches(scorer, grouped, gt) if export_scenes else None
    return q, scenes


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kind", choices=("dense", "ds"), required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--budgets", type=int, nargs="+", default=[5, 6, 8])
    p.add_argument("--splits", nargs="+", default=["clean_100", "official_val", "test-dev"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--export-scenes", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock, digest, _, cohort_meta = _validate_freeze()
    settings = dict(lock["settings"], half=False)

    split_data = {}
    for sp in args.splits:
        if sp == "clean_100":
            cgt, _, _ = load_clean(lock["settings"], cohort_meta)
            split_data[sp] = (cgt, {"reference_budget": {"tiny_fp_per_image": 10.0, "all_fp_per_image": 20.0}, "rounded_tiny_fp_budget": 10.0})
        else:
            gt, meta, _ = load_split(sp, cohort_meta, digest)
            split_data[sp] = (gt, meta)

    rows = []
    budgets = [None] if args.kind == "dense" else args.budgets
    for b in budgets:
        if args.kind == "dense":
            model, shape = load_dense_ema(args.ckpt, device)
            disjoint = True
            label = args.name
        else:
            model, disjoint = load_ds_ema_with_meta(args.ckpt, b, device)
            shape = INPUT_SHAPE
            label = f"{args.name}_M{b}"

        locked_thr = None
        for sp in args.splits:
            gt, meta = split_data[sp]
            print(f"[Eval] {label} on {sp}...", flush=True)
            q, scenes = evaluate_model_on_split(
                args.kind, model, shape, gt, settings, device,
                meta["reference_budget"], meta["rounded_tiny_fp_budget"],
                locked_conf=locked_thr if sp != "clean_100" else None,
                export_scenes=args.export_scenes and sp in ("official_val", "test-dev"),
                disjoint_global_p4=disjoint,
            )
            if sp == "clean_100":
                # Lock deployment threshold at clean_100 10.0 tiny FP/img operating point
                locked_thr = q.get("threshold_at_tiny_fp_10.0")
            row = {
                "method": label,
                "kind": args.kind,
                "budget": b,
                "input_shape": f"{shape[0]}x{shape[1]}",
                "checkpoint": str(args.ckpt),
                "checkpoint_sha256": checksum(args.ckpt),
                "split": sp,
                **q,
            }
            rows.append(row)
            print(
                f"  -> {label} [{sp}]: AllAP={q['all_ap50_95']*100:.2f} | AllAP50={q['all_ap50']*100:.2f} | "
                f"TinyAP={q['tiny_ap50_95']*100:.2f} | TinyR={q['tiny_recall']*100:.2f} | "
                f"IsoFP_ref={q['tiny_recall_at_tiny_fp_ref']*100:.2f} | TinyFP={q['tiny_fp_per_image']:.2f}",
                flush=True,
            )
            if scenes is not None:
                (args.out_dir / f"scene_matches_{label}_{sp}.json").write_text(json.dumps(scenes), encoding="utf-8")
        del model
        torch.cuda.empty_cache()

    csv_path = args.out_dir / f"eval_{args.name}.csv"
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (args.out_dir / f"eval_{args.name}.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved evaluation to {csv_path}", flush=True)


if __name__ == "__main__":
    main()
