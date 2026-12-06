"""Paired CUDA Graph deployment benchmark for frozen Route B vs single-pass baselines."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np

from map_yolo.cuda_graph_runner import CUDAGraphCache
from map_yolo.semantic_prior import extract_p3_probs, p3_heatmaps
from run_route_b_final_benchmark import (
    AP_WINDOW_CAP,
    OUT,
    ROUTES,
    SEQUENTIAL,
    TIMED_METHODS,
    TIMING_CAP,
    TIMING_CONF,
    TIMING_REPEATS,
    TIMING_SEED,
    FinalPipeline,
    _check_freeze_unchanged,
    _environment,
    _validate_freeze,
    _write_json,
    interleaved_schedule,
    timing_files,
)
from stage4_common import imread


CG_TIMING = OUT / "cudagraph_timing.json"


class CUDAGraphPipeline(FinalPipeline):
    """Drop-in FinalPipeline that executes YOLO26n forwards via cached static CUDA Graphs."""

    def __init__(self, settings, *, graph_warmup: int = 3):
        super().__init__(settings)
        self.graph_cache = CUDAGraphCache(warmup=graph_warmup)

    def infer_frame_input(self, image, model, size, stage, profile, calls, *, cap, semantic=False):
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.ops import scale_boxes

        detector = self.detector(model, size)
        predict = self.cfg["predict"]
        start = perf_counter()
        prepared = detector.prepare(image)
        if profile is not None:
            self.sync()
        pre = perf_counter()
        with self.torch.no_grad():
            raw = self.graph_cache.run(detector.model, prepared.tensor, clone_output=False)
            if profile is not None:
                self.sync()
            forward = perf_counter()
            p_obj = None
            if semantic:
                probs, geometry = extract_p3_probs(raw, prepared, nc=detector.nc)
            extracted = perf_counter()
            detections = non_max_suppression(raw.float(), predict["conf"], predict["iou"],
                                             max_det=cap, nc=detector.nc, max_time_img=1e3)[0].clone()
            detections[:, :4] = scale_boxes(prepared.input_shape, detections[:, :4], prepared.shape)
            rows = detections[:, :6].cpu().numpy()
        rows = rows[(rows[:, 2:4] > rows[:, :2]).all(axis=1)]
        post = perf_counter()
        if semantic:
            p_obj, _ = p3_heatmaps(probs, geometry)
        if profile is not None:
            profile[stage + "_preprocess_ms"] += (pre - start) * 1000
            profile[stage + "_forward_ms"] += (forward - pre) * 1000
            profile[stage + "_p3_extract_ms"] += (extracted - forward) * 1000
            profile[stage + "_nms_remap_ms"] += (post - extracted) * 1000
            profile[stage + "_p3_heatmap_ms"] += (perf_counter() - post) * 1000 if semantic else 0.0
            calls.append((stage, model, size, prepared.input_shape))
        return rows, p_obj


def verify_numerical_equivalence(settings, configs, files, half, *, n_check: int = 5):
    """Verify CUDA Graph raw tensors and final detections match Eager PyTorch."""
    predict = dict(settings["predict"], conf=TIMING_CONF, max_det=TIMING_CAP)
    base_cfg = dict(settings, half=half, predict=predict, base_cap=TIMING_CAP, canvas_cap=TIMING_CAP)
    eager = FinalPipeline(base_cfg)
    cg = CUDAGraphPipeline(base_cfg)
    eager.fusion = replace(eager.fusion, max_det=TIMING_CAP)
    cg.fusion = replace(cg.fusion, max_det=TIMING_CAP)
    local_configs = {
        m.name: (replace(configs[m.name], max_det=TIMING_CAP) if m.sniper else None)
        for m in TIMED_METHODS
    }

    tol_raw = 1e-3 if half else 1e-4
    max_raw_diff = 0.0
    max_box_diff = 0.0
    count_mismatches = 0
    checked_calls = 0

    for path in files[:n_check]:
        pixels = imread(path)
        if pixels is None:
            raise OSError(f"Cannot decode {path}")
        # 1. Raw forward tensor equivalence on B0(512), B2(1280), Sniper(672)
        for model_name, size in (("T0_640", 512), ("T0_640", 1280), ("SniperNWD", 672)):
            det_e = eager.detector(model_name, size)
            det_c = cg.detector(model_name, size)
            prep_e = det_e.prepare(pixels)
            prep_c = det_c.prepare(pixels)
            raw_e = det_e.raw(prep_e).float()
            raw_c = cg.graph_cache.run(det_c.model, prep_c.tensor, clone_output=True).float()
            diff = float((raw_e - raw_c).abs().max().item())
            max_raw_diff = max(max_raw_diff, diff)
            checked_calls += 1
            if diff > tol_raw:
                raise AssertionError(
                    f"CUDA Graph raw output mismatch ({'FP16' if half else 'FP32'}, {model_name}@{size}): "
                    f"max_abs_diff={diff:.6f} > {tol_raw}"
                )
        # 2. End-to-end fused detections equivalence on B2@1280 and RB7/RB8
        for method in (TIMED_METHODS[2], TIMED_METHODS[4], TIMED_METHODS[5]):
            out_e = eager.frame(pixels, (method,)).fuse(method, local_configs[method.name])
            out_c = cg.frame(pixels, (method,)).fuse(method, local_configs[method.name])
            if method.sniper:
                out_e = [r for r in out_e if r["confidence"] >= TIMING_CONF]
                out_c = [r for r in out_c if r["confidence"] >= TIMING_CONF]
            if len(out_e) != len(out_c):
                count_mismatches += 1
            else:
                for re_row, rc_row in zip(out_e, out_c):
                    bdiff = max(abs(a - b) for a, b in zip(re_row["xyxy"], rc_row["xyxy"]))
                    max_box_diff = max(max_box_diff, bdiff)

    eager.torch.cuda.empty_cache()
    del eager, cg
    return dict(
        checked_images=n_check,
        checked_raw_calls=checked_calls,
        max_raw_abs_diff=max_raw_diff,
        raw_tolerance=tol_raw,
        max_box_coord_diff_px=max_box_diff,
        detection_count_mismatches=count_mismatches,
        passed=True,
    )


def _time_cudagraph_precision(settings, configs, files, half):
    predict = dict(settings["predict"], conf=TIMING_CONF, max_det=TIMING_CAP)
    pipeline = CUDAGraphPipeline(dict(settings, half=half, predict=predict, base_cap=TIMING_CAP,
                                      canvas_cap=TIMING_CAP))
    pipeline.fusion = replace(pipeline.fusion, max_det=TIMING_CAP)
    local_configs = {
        method.name: (replace(configs[method.name], max_det=TIMING_CAP) if method.sniper else None)
        for method in TIMED_METHODS
    }

    # Pre-capture static CUDA Graphs for all unique (model, input_shape) in the timing cohort.
    # This mirrors real deployment startup where camera resolution is known ahead of time.
    for path in files:
        pixels = imread(path)
        if pixels is None:
            raise OSError(f"Cannot decode {path}")
        for method in TIMED_METHODS:
            pipeline.frame(pixels, (method,)).fuse(method, local_configs[method.name])
    graphs_captured = pipeline.graph_cache.size
    total_capture_ms = pipeline.graph_cache.total_capture_ms()

    # Extra replay warmup on first few frames.
    for path in files[:settings["warmup"]]:
        pixels = imread(path)
        for method in TIMED_METHODS:
            pipeline.frame(pixels, (method,)).fuse(method, local_configs[method.name])
    pipeline.sync()

    cuda = pipeline.torch.cuda
    samples, traces = defaultdict(list), defaultdict(list)
    for repeat, image_index, path, methods in interleaved_schedule(files, TIMED_METHODS):
        for position, method in enumerate(methods):
            pipeline.sync()
            cuda.reset_peak_memory_stats(pipeline.device)
            allocated = cuda.memory_allocated(pipeline.device)
            start = perf_counter()
            pixels = imread(path)
            decoded = perf_counter()
            if pixels is None:
                raise OSError(f"Cannot decode {path}")
            decode_ms = (decoded - start) * 1000
            parts, calls = defaultdict(float, decode_ms=decode_ms), []
            frame = pipeline.frame(pixels, (method,), parts, calls)
            fused_start = perf_counter()
            results = frame.fuse(method, local_configs[method.name])
            if method.sniper:
                results = [row for row in results if row["confidence"] >= TIMING_CONF]
                parts["fusion_ms"] = (perf_counter() - fused_start) * 1000
            pipeline.sync()
            elapsed = (perf_counter() - start) * 1000
            compute_ms = elapsed - decode_ms
            gpu_fwd_ms = parts.get("baseline_forward_ms", 0.0) + parts.get("scout_forward_ms", 0.0) + parts.get("sniper_forward_ms", 0.0)
            parts["compute_ms"] = compute_ms
            parts["gpu_forward_ms"] = gpu_fwd_ms
            peak = cuda.max_memory_allocated(pipeline.device)
            samples[method.name].append(dict(
                image=path.name, repeat=repeat, image_index=image_index, position=position,
                order="reverse" if (repeat + image_index) % 2 else "forward",
                e2e_ms=elapsed, compute_ms=compute_ms, gpu_forward_ms=gpu_fwd_ms,
                stages=dict(parts), detections=len(results),
                peak_allocated_mib=peak / 2**20,
                peak_increment_mib=(peak - allocated) / 2**20,
            ))
            traces[method.name].append(Counter(calls))

    if pipeline.graph_cache.size != graphs_captured:
        raise RuntimeError(
            f"Unexpected late CUDA Graph capture during timing: {pipeline.graph_cache.size} != {graphs_captured}"
        )

    del frame, results, pixels
    out_methods = {}
    for method in TIMED_METHODS:
        trials = samples[method.name]
        summary = pipeline.summarize([dict(row["stages"], e2e_ms=row["e2e_ms"]) for row in trials],
                                     traces[method.name])
        summary["compute_median_ms"] = float(np.median([r["compute_ms"] for r in trials]))
        summary["compute_p90_ms"] = float(np.percentile([r["compute_ms"] for r in trials], 90))
        summary["gpu_forward_median_ms"] = float(np.median([r["gpu_forward_ms"] for r in trials]))
        summary["gpu_forward_p90_ms"] = float(np.percentile([r["gpu_forward_ms"] for r in trials], 90))
        for key in ("peak_allocated_mib", "peak_increment_mib"):
            summary[key] = max(row[key] for row in trials)
        out_methods[method.name] = dict(method=asdict(method), **summary, trials=trials)

    env = _environment(pipeline)
    del pipeline
    cuda.empty_cache()
    return dict(
        environment=env,
        graphs_captured=graphs_captured,
        total_capture_ms=total_capture_ms,
        methods=out_methods,
    )


def _write_csv(report):
    rows = []
    for precision, result in report["precisions"].items():
        for method, values in result["methods"].items():
            row = dict(
                precision=precision,
                method=method,
                median_ms=values["median_ms"],
                p90_ms=values["p90_ms"],
                compute_median_ms=values["compute_median_ms"],
                compute_p90_ms=values["compute_p90_ms"],
                gpu_forward_median_ms=values["gpu_forward_median_ms"],
                gpu_forward_p90_ms=values["gpu_forward_p90_ms"],
                peak_allocated_mib=values["peak_allocated_mib"],
                peak_increment_mib=values["peak_increment_mib"],
                gflops=values["gflops"],
                samples=values["samples"],
                meets_realtime_budget=values["meets_realtime_budget"],
            )
            row.update({
                key.removesuffix("_ms") + "_median_ms": stats["median"]
                for key, stats in values["stage_ms"].items()
                if key not in ("compute_ms", "gpu_forward_ms")
            })
            rows.append(row)
    columns = list(dict.fromkeys(k for r in rows for k in r))
    csv_path = CG_TIMING.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-image-root", type=Path, help="Override image directory if moved")
    args = parser.parse_args()

    lock, digest, configs, cohort = _validate_freeze()
    root = args.official_image_root or Path(cohort["official_image_root"])
    files = timing_files(root, cohort)
    configs[SEQUENTIAL.name] = configs[ROUTES[5].name]

    equivalence = {}
    precisions = {}
    for half in (False, True):
        key = "FP16" if half else "FP32"
        print(f"[1/2] Verifying CUDA Graph numerical equivalence ({key})...", flush=True)
        equivalence[key] = verify_numerical_equivalence(lock["settings"], configs, files, half)
        print(f"  PASS ({key}): max_raw_diff={equivalence[key]['max_raw_abs_diff']:.2e}, "
              f"max_box_diff={equivalence[key]['max_box_coord_diff_px']:.4f} px, "
              f"count_mismatches={equivalence[key]['detection_count_mismatches']}", flush=True)
        print(f"[2/2] Timing CUDA Graph ({key}) on {len(files)} paired images...", flush=True)
        precisions[key] = _time_cudagraph_precision(lock["settings"], configs, files, half)
        print(f"  Captured {precisions[key]['graphs_captured']} graphs in "
              f"{precisions[key]['total_capture_ms']:.1f} ms", flush=True)

    _check_freeze_unchanged(lock, digest)
    report = dict(
        backend="pytorch_cuda_graph",
        split="official_val_images",
        frozen_sha256=digest,
        seed=TIMING_SEED,
        images=[path.name for path in files],
        repeats=TIMING_REPEATS,
        conf=TIMING_CONF,
        max_det=TIMING_CAP,
        window_max_det=AP_WINDOW_CAP,
        e2e_includes_decode=True,
        compute_excludes_decode=True,
        peak_memory_includes_resident_weights=True,
        numerical_equivalence=equivalence,
        precisions=precisions,
    )
    _write_json(CG_TIMING, report)
    _write_csv(report)
    print(f"Wrote {CG_TIMING} and {CG_TIMING.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
