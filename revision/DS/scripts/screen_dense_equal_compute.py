"""DS Section 3.2 Equal-Compute Dense Screening (FLOPs, isolated VRAM, paired FP16 latency, accuracy).

Screens Dense YOLO26n across input long-sides (640, 768, 832, 896, 960, 992, 1024, 1088, 1152, 1280)
under BOTH auto-rectangular letterbox AND static 16:9-like fixed shape (control for 1 CUDA Graph vs 2),
alongside DualScaleSparseDetector (M=4, 5, 6, 8) using the exact same FlopCounterMode, isolated-process
peak GPU memory protocol (Section 5.1), paired FP16 CUDA Graph timing on the frozen 30 test-dev cohort,
and clean_100 + official_val accuracy evaluation with existing frozen weights (T0_1280 & DS-Rank last/best).
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import multiprocessing as mp
import os
import sys
import traceback
from collections import defaultdict
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics.data.augment import LetterBox
from ultralytics.utils.nms import non_max_suppression

import bench_route3_fovea_p2_speed as speed
from benchmark_controlled_fusion_and_testdev import _decode
from eval_route3_dual_scale import load_ema_detector
from eval_route3_fovea_p2 import load_split, postprocess, score_predictions
from map_yolo.cuda_graph_runner import CUDAGraphCache
from map_yolo.dual_scale_sparse import INFERENCE_BUDGETS, INPUT_SHAPE
from map_yolo.fovea_p2_train import letterbox as ds_letterbox
from map_yolo.stage1 import Prepared, Stage1Detector
from run_route_b_final_benchmark import (
    FinalQuality,
    FrameCache,
    _fusion_config,
    _rows,
    _validate_freeze,
    selection_cohort,
)
from train_route3_fovea_p2 import T0_640, checksum

OUT_DIR = ROOT / "revision/DS/results/equal_compute_screen"
T0_1280 = ROOT / "runs/route_b/baselines/T0_1280/weights/last.pt"
DS_RANK_LAST = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/last.pt"
DS_RANK_BEST = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/best.pt"

# Static fixed 32-aligned shapes matching 768x1280 aspect ratio (0.60)
DENSE_SPECS = [
    {"name": "Dense_640_auto", "imgsz": 640, "static_shape": None},
    {"name": "Dense_768_auto", "imgsz": 768, "static_shape": None},
    {"name": "Dense_832_auto", "imgsz": 832, "static_shape": None},
    {"name": "Dense_896_auto", "imgsz": 896, "static_shape": None},
    {"name": "Dense_960_auto", "imgsz": 960, "static_shape": None},
    {"name": "Dense_992_auto", "imgsz": 992, "static_shape": None},
    {"name": "Dense_1024_auto", "imgsz": 1024, "static_shape": None},
    {"name": "Dense_1088_auto", "imgsz": 1088, "static_shape": None},
    {"name": "Dense_1152_auto", "imgsz": 1152, "static_shape": None},
    {"name": "Dense_1280_auto", "imgsz": 1280, "static_shape": None},
    # Static single-graph controls (0.6 * long_side rounded to multiple of 32 -> same aspect ratio as DS 768x1280!)
    {"name": "Dense_960_static", "imgsz": 960, "static_shape": (576, 960)},
    {"name": "Dense_992_static", "imgsz": 992, "static_shape": (608, 992)},
    {"name": "Dense_1024_static", "imgsz": 1024, "static_shape": (608, 1024)},
    {"name": "Dense_1088_static", "imgsz": 1088, "static_shape": (640, 1088)},
    {"name": "Dense_1152_static", "imgsz": 1152, "static_shape": (704, 1152)},
    {"name": "Dense_1280_static", "imgsz": 1280, "static_shape": (768, 1280)},
]


class FlexRunner:
    """Unified FP16 CUDA Graph runner for Dense (auto or static shape) and DualScale."""

    def __init__(self, model, device, *, imgsz: int | None = None, static_shape: tuple[int, int] | None = None, stride: int = 32):
        self.model = model
        self.device = device
        self.imgsz = imgsz
        self.static_shape = static_shape
        self.stride = stride
        self.graph = CUDAGraphCache()
        self.host_inputs: dict[tuple[int, int], torch.Tensor] = {}

    def prepare(self, image: np.ndarray) -> Prepared:
        h, w = image.shape[:2]
        if self.static_shape is not None:
            th, tw = self.static_shape
            gain = min(th / h, tw / w)
            rw, rh = round(w * gain), round(h * gain)
            dw, dh = tw - rw, th - rh
            shape = (th, tw)
        else:
            th = tw = self.imgsz
            gain = min(th / h, tw / w)
            rw, rh = round(w * gain), round(h * gain)
            dw, dh = (tw - rw) % self.stride, (th - rh) % self.stride
            shape = (rh + dh, rw + dw)
        if shape not in self.host_inputs:
            self.host_inputs[shape] = torch.empty((*shape, 3), dtype=torch.uint8, pin_memory=True)
        pinned = self.host_inputs[shape]
        canvas = pinned.numpy()
        left, top = dw // 2, dh // 2
        if dw or dh:
            canvas.fill(114)
        content = canvas[top : top + rh, left : left + rw]
        if (rw, rh) == (w, h):
            np.copyto(content, image)
        else:
            cv2.resize(image, (rw, rh), dst=content, interpolation=cv2.INTER_LINEAR)
        tensor = pinned.to(self.device, non_blocking=True).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor.to(dtype=torch.float16, memory_format=torch.contiguous_format).div_(255)
        return Prepared(tensor, (h, w), shape)

    def eager(self, tensor: torch.Tensor) -> torch.Tensor:
        out = self.model(tensor)
        return out[0] if isinstance(out, tuple) else out

    def postprocess(self, raw: torch.Tensor, prepared: Prepared):
        return speed.Runner.remap(speed.dense_nms(raw.cpu()), prepared)


def _make_flex_runner(spec: dict, device: torch.device, weights_path: Path):
    if spec.get("kind") == "ds":
        model = load_ema_detector(weights_path, spec["budget"], device)
        model.half().to(memory_format=torch.channels_last)
        return FlexRunner(model, device, static_shape=INPUT_SHAPE)
    det = Stage1Detector(weights_path, imgsz=spec["imgsz"], device=str(device), half=True, e2e=False)
    det.model.to(memory_format=torch.channels_last)
    return FlexRunner(det.model, device, imgsz=spec["imgsz"], static_shape=spec["static_shape"], stride=det.stride)


def _isolated_profile_worker(conn, spec: dict, weights_path_str: str, device_str: str):
    """Run isolated CUDA process for exact peak allocated/reserved VRAM, FLOPs, and graph parity."""
    try:
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))
        device = torch.device(device_str)
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(1.0, device)
        torch.set_num_threads(1)
        cv2.setNumThreads(0)

        cohort, _ = speed.load_timing_cohort()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        runner = _make_flex_runner(spec, device, Path(weights_path_str))

        shapes = {}
        shape_seq = []
        max_raw, max_post = 0.0, 0.0
        with torch.no_grad():
            for path, meta in cohort:
                pixels = speed.decode(path, meta)
                prep = runner.prepare(pixels)
                tensor = prep.tensor
                skey = f"{tensor.shape[-2]}x{tensor.shape[-1]}"
                if skey not in shapes:
                    with FlopCounterMode(display=False) as fc:
                        runner.eager(tensor)
                    ops = fc.get_flop_counts()["Global"]
                    shapes[skey] = {
                        "conv_gflops": ops[torch.ops.aten.convolution] / 1e9,
                        "counted_gflops": fc.get_total_flops() / 1e9,
                    }
                shape_seq.append(skey)
                eager = runner.eager(tensor)
                graph = runner.graph.run(runner.model, tensor, clone_output=False)
                max_raw = max(max_raw, float((graph.float() - eager.float()).abs().max().item()))
                gr, er = runner.postprocess(graph, prep), runner.postprocess(eager, prep)
                if gr.shape != er.shape:
                    raise RuntimeError(f"Parity count mismatch on {path.name}")
                max_post = max(max_post, float(np.abs(gr - er).max(initial=0.0)))

        # Record device-level memory info alongside PyTorch allocated/reserved
        free_b, total_b = torch.cuda.mem_get_info(device)
        res = {
            "status": "ok",
            "name": spec["name"],
            "params": sum(p.numel() for p in runner.model.parameters()),
            "graphs": runner.graph.size,
            "shapes": shapes,
            "unique_shapes": sorted(shapes.keys()),
            "conv_gflops": float(np.mean([shapes[s]["conv_gflops"] for s in shape_seq])),
            "counted_gflops": float(np.mean([shapes[s]["counted_gflops"] for s in shape_seq])),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (2 ** 20),
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (2 ** 20),
            "device_used_mib": (total_b - free_b) / (2 ** 20),
            "raw_max_abs_diff": max_raw,
            "detection_max_abs_diff": max_post,
        }
        conn.send(res)
    except Exception:
        conn.send({"status": "error", "name": spec["name"], "error": traceback.format_exc()})
    finally:
        conn.close()


def run_isolated_profile(spec: dict, weights_path: Path, device_str: str) -> dict:
    ctx = mp.get_context("spawn")
    rx, tx = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_isolated_profile_worker, args=(tx, spec, str(weights_path), device_str))
    p.start()
    tx.close()
    res = rx.recv()
    rx.close()
    p.join()
    if p.exitcode != 0 or res.get("status") != "ok":
        raise RuntimeError(f"Profile failed for {spec['name']}: {res}")
    return res


@torch.no_grad()
def run_paired_timing(all_specs: list[tuple[dict, Path]], device: torch.device, repeats: int = 2):
    """Paired rotated FP16 CUDA Graph timing across all Dense resolutions + DS budgets."""
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    cv2.setNumThreads(0)
    cohort, _ = speed.load_timing_cohort()

    runners = {}
    for spec, wpath in all_specs:
        r = _make_flex_runner(spec, device, wpath)
        for path, meta in cohort:
            pixels = speed.decode(path, meta)
            prep = r.prepare(pixels)
            raw = r.graph.run(r.model, prep.tensor, clone_output=False)
            r.postprocess(raw, prep)
        runners[spec["name"]] = r

    torch.cuda.synchronize(device)
    events = (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
    events[0].record(); events[1].record(); events[1].synchronize()

    names = list(runners.keys())
    trials = {n: [] for n in names}
    for rep, img_idx, pos, name, path, meta in speed.paired_schedule(cohort, names, repeats):
        r = runners[name]
        t = speed.timed_trial(r, path, meta, events)
        trials[name].append(dict(image=path.name, repeat=rep, order=pos, **t))

    timing_summary = {}
    for name in names:
        row = {}
        for metric in ("decode", "e2e", "graph_forward"):
            vals = [t[f"{metric}_ms"] for t in trials[name]]
            med, p90 = np.percentile(vals, (50, 90)).tolist()
            row[f"{metric}_median_ms"] = med
            row[f"{metric}_p90_ms"] = p90
        timing_summary[name] = row

    del runners
    gc.collect()
    torch.cuda.empty_cache()
    return timing_summary, trials


@torch.inference_mode()
def eval_dense_on_split(weights_path: Path, spec: dict, gt: dict, settings: dict, device: torch.device, reference: dict, rounded_budget: float):
    """Evaluate a Dense YOLO26n checkpoint at a given imgsz / static_shape using exact frozen VisDrone scorer."""
    det = Stage1Detector(weights_path, imgsz=spec["imgsz"], device=str(device), half=False, e2e=False)
    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))
    grouped = defaultdict(list)
    pred_cfg = settings["predict"]

    if spec["static_shape"] is not None:
        th, tw = spec["static_shape"]
        for im in gt["images"]:
            pixels = _decode(gt, im)
            h, w = pixels.shape[:2]
            boxed, gain, pad, _ = ds_letterbox(pixels, (th, tw))
            gains = (round(h * gain) / h, round(w * gain) / w)
            tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
            raw = det.model(tensor)
            raw = raw[0] if isinstance(raw, tuple) else raw
            rows = _rows(postprocess(raw, (h, w), gains, pad, pred_cfg, scorer.fusion.max_det))
            eid = im["id"]
            excluded = scorer.excluded_boxes(eid, FrameCache((h, w), {"dense": rows}, {}, {}, {}))
            grouped.update(scorer.grouped(eid, rows, excluded))
    else:
        for im in gt["images"]:
            pixels = _decode(gt, im)
            h, w = pixels.shape[:2]
            raw_rows = det.detect(pixels, mode="nms", conf=pred_cfg["conf"], iou=pred_cfg["iou"], max_det=scorer.fusion.max_det)
            rows = _rows(raw_rows)
            eid = im["id"]
            excluded = scorer.excluded_boxes(eid, FrameCache((h, w), {"dense": rows}, {}, {}, {}))
            grouped.update(scorer.grouped(eid, rows, excluded))

    del det
    gc.collect()
    torch.cuda.empty_cache()
    return score_predictions(scorer, grouped, reference, rounded_budget)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--skip-accuracy", action="store_true")
    parser.add_argument("--only-accuracy", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ds_specs = [{"name": f"DS_Rank_M{m}", "kind": "ds", "budget": m} for m in INFERENCE_BUDGETS]
    all_specs = [(s, T0_1280) for s in DENSE_SPECS] + [(s, DS_RANK_LAST) for s in ds_specs]

    if args.only_accuracy:
        saved = json.loads((OUT_DIR / "resource_and_timing_screen.json").read_text(encoding="utf-8"))
        profiles = saved["profiles"]
    else:
        print("=== 1. Isolated CUDA Process Profiling (FLOPs, Peak Alloc/Res VRAM, Parity) ===", flush=True)
        profiles = {}
        for spec, wpath in all_specs:
            prof = run_isolated_profile(spec, wpath, args.device)
            profiles[spec["name"]] = prof
            print(
                f"  {spec['name']:20s} | GF={prof['counted_gflops']:6.3f} | "
                f"Alloc={prof['peak_allocated_mib']:5.1f} Res={prof['peak_reserved_mib']:5.1f} MiB | "
                f"Graphs={prof['graphs']} Shapes={prof['unique_shapes']}",
                flush=True,
            )

        print("\n=== 2. Paired Rotated FP16 CUDA Graph Timing (30 frozen test-dev x 2 repeats) ===", flush=True)
        timing_summary, trials = run_paired_timing(all_specs, device, repeats=args.repeats)
        for name, ts in timing_summary.items():
            print(
                f"  {name:20s} | Graph med/p90={ts['graph_forward_median_ms']:5.2f}/{ts['graph_forward_p90_ms']:5.2f} ms | "
                f"E2E med/p90={ts['e2e_median_ms']:5.2f}/{ts['e2e_p90_ms']:5.2f} ms",
                flush=True,
            )

        # Save resource + timing table immediately before accuracy screening
        res_rows = []
        for spec, _ in all_specs:
            n = spec["name"]
            p = profiles[n]
            t = timing_summary[n]
            res_rows.append({
                "method": n,
                "imgsz": spec.get("imgsz", 1280),
                "static_shape": "x".join(map(str, spec["static_shape"])) if spec.get("static_shape") else ("768x1280" if spec.get("kind") == "ds" else "auto"),
                "params": p["params"],
                "graphs": p["graphs"],
                "unique_shapes": ";".join(p["unique_shapes"]),
                "conv_gflops": round(p["conv_gflops"], 4),
                "counted_gflops": round(p["counted_gflops"], 4),
                "peak_allocated_mib": round(p["peak_allocated_mib"], 2),
                "peak_reserved_mib": round(p["peak_reserved_mib"], 2),
                "graph_median_ms": round(t["graph_forward_median_ms"], 3),
                "graph_p90_ms": round(t["graph_forward_p90_ms"], 3),
                "e2e_median_ms": round(t["e2e_median_ms"], 3),
                "e2e_p90_ms": round(t["e2e_p90_ms"], 3),
                "raw_max_abs_diff": p["raw_max_abs_diff"],
                "detection_max_abs_diff": p["detection_max_abs_diff"],
            })

        with (OUT_DIR / "resource_and_timing_screen.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(res_rows[0]))
            w.writeheader()
            w.writerows(res_rows)
        (OUT_DIR / "resource_and_timing_screen.json").write_text(
            json.dumps({"rows": res_rows, "profiles": profiles, "trials": trials}, indent=2) + "\n", encoding="utf-8"
        )

    if args.skip_accuracy:
        return

    print("\n=== 3. Zero-Shot Multi-Resolution Accuracy Screening on clean_100 (T0_1280 & T0_640) ===", flush=True)
    lock, digest, _, cohort_meta = _validate_freeze()
    settings = dict(lock["settings"], half=False)
    # Use clean_100 (reconstructed safely if needed via eval_route1 helper)
    from eval_route1_ctcf_confirm_and_6k8k import load_clean
    clean_gt, _, _ = load_clean(lock["settings"], cohort_meta)
    # Compute reference Tiny FP/img of T0_1280@1280 on clean_100 first
    dummy_ref = {"tiny_fp_per_image": 10.0, "all_fp_per_image": 20.0}
    t0_1280_clean = eval_dense_on_split(T0_1280, {"name": "Dense_1280_auto", "imgsz": 1280, "static_shape": None}, clean_gt, settings, device, dummy_ref, 10.0)
    ref_clean = t0_1280_clean["tiny_fp_per_image"]
    ref_clean_dict = {"tiny_fp_per_image": ref_clean, "all_fp_per_image": 20.0}

    screen_specs = [
        {"name": "Dense_640_auto", "imgsz": 640, "static_shape": None},
        {"name": "Dense_896_auto", "imgsz": 896, "static_shape": None},
        {"name": "Dense_960_auto", "imgsz": 960, "static_shape": None},
        {"name": "Dense_992_auto", "imgsz": 992, "static_shape": None},
        {"name": "Dense_1024_auto", "imgsz": 1024, "static_shape": None},
        {"name": "Dense_1152_auto", "imgsz": 1152, "static_shape": None},
        {"name": "Dense_1280_auto", "imgsz": 1280, "static_shape": None},
        {"name": "Dense_992_static", "imgsz": 992, "static_shape": (608, 992)},
        {"name": "Dense_1024_static", "imgsz": 1024, "static_shape": (608, 1024)},
        {"name": "Dense_1280_static", "imgsz": 1280, "static_shape": (768, 1280)},
    ]
    acc_rows = []
    for sp in screen_specs:
        q = eval_dense_on_split(T0_1280, sp, clean_gt, settings, device, ref_clean_dict, round(ref_clean, 2))
        row = {
            "split": "clean_100",
            "weights": "T0_1280_e15_last",
            "method": sp["name"],
            "counted_gflops": round(profiles[sp["name"]]["counted_gflops"], 4),
            "all_ap50_95": q["all_ap50_95"],
            "all_ap50": q["all_ap50"],
            "tiny_ap50_95": q["tiny_ap50_95"],
            "tiny_ap50": q["tiny_ap50"],
            "tiny_recall": q["tiny_recall"],
            "tiny_fp_per_image": q["tiny_fp_per_image"],
            "tiny_recall_at_ref_fp": q["tiny_recall_at_tiny_fp_ref"],
        }
        acc_rows.append(row)
        print(
            f"  clean_100 {sp['name']:18s} | GF={row['counted_gflops']:6.3f} | "
            f"AllAP={row['all_ap50_95']*100:5.2f} | TinyAP={row['tiny_ap50_95']*100:5.2f} | "
            f"TinyR={row['tiny_recall']*100:5.2f} | IsoFP={row['tiny_recall_at_ref_fp']*100:5.2f}",
            flush=True,
        )

    # Also evaluate DS_Rank_last M=4,5,6,8 on clean_100 for direct screening comparison
    from eval_route3_dual_scale import evaluate_split as eval_ds_split
    for m in INFERENCE_BUDGETS:
        model = load_ema_detector(DS_RANK_LAST, m, device)
        q = eval_ds_split(model, clean_gt, settings, device, ref_clean_dict, round(ref_clean, 2))
        del model
        torch.cuda.empty_cache()
        row = {
            "split": "clean_100",
            "weights": "DS_Rank_e35_last",
            "method": f"DS_Rank_M{m}",
            "counted_gflops": round(profiles[f"DS_Rank_M{m}"]["counted_gflops"], 4),
            "all_ap50_95": q["all_ap50_95"],
            "all_ap50": q["all_ap50"],
            "tiny_ap50_95": q["tiny_ap50_95"],
            "tiny_ap50": q["tiny_ap50"],
            "tiny_recall": q["tiny_recall"],
            "tiny_fp_per_image": q["tiny_fp_per_image"],
            "tiny_recall_at_ref_fp": q["tiny_recall_at_tiny_fp_ref"],
            "gate_tile_recall": q["gate_tile_recall"],
        }
        acc_rows.append(row)
        print(
            f"  clean_100 {row['method']:18s} | GF={row['counted_gflops']:6.3f} | "
            f"AllAP={row['all_ap50_95']*100:5.2f} | TinyAP={row['tiny_ap50_95']*100:5.2f} | "
            f"TinyR={row['tiny_recall']*100:5.2f} | IsoFP={row['tiny_recall_at_ref_fp']*100:5.2f} | "
            f"GateR={row['gate_tile_recall']*100:5.2f}",
            flush=True,
        )

    with (OUT_DIR / "clean100_accuracy_screen.csv").open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(k for r in acc_rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(acc_rows)
    (OUT_DIR / "clean100_accuracy_screen.json").write_text(json.dumps(acc_rows, indent=2) + "\n", encoding="utf-8")
    print(f"Saved all screening results to {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
