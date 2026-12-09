"""Evaluate VisDrone single-pass baselines on the frozen DS holdouts.

Run with --device cuda:0 on an RTX 5060. Missing YOLO26n runs are trained
on the Stage-4 dataset, then each checkpoint is profiled in a fresh process.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

DS = Path(__file__).resolve().parents[1]
ROOT = DS.parents[1]
OUT = DS / "results/external_baselines"
DATASET = ROOT / "runs/stage4/data/yolo/dataset.yaml"
YOLO26N = ROOT / "weights/yolo26n.pt"
TIMING_MANIFEST = ROOT / "runs/route_b/final/frozen_testdev_timing.json"
SPLIT_COUNTS = {"official_val": 548, "test-dev": 1610}
EPOCHS, BATCH, SEED = 15, 8, 42
TIMING_REPEATS = 2
METRICS = {"AllAP": "all_ap50_95", "AllAP50": "all_ap50", "TinyAP": "tiny_ap50_95",
           "TinyR": "tiny_recall", "IsoFP_ref": "tiny_recall_at_tiny_fp_ref", "TinyFP": "tiny_fp_per_image"}


@dataclass(frozen=True)
class Baseline:
    name: str
    checkpoint: Path
    input_size: int
    mode: str = "nms"
    optional: bool = False
    train: bool = False


BASELINES = (
    # Both T0 checkpoints carry yolo26n.yaml. Their historical inference uses the one-to-many head.
    Baseline("T0_640", ROOT / "runs/stage4/training/T0_640/weights/last.pt", 640),
    Baseline("T0_1280", ROOT / "runs/route_b/baselines/T0_1280/weights/last.pt", 1280, optional=True),
    Baseline("YOLO26s-640", ROOT / "revision/PX/runs/yolo26s_visdrone_640/weights/best.pt", 640),
    Baseline("YOLO26n-640", DS / "runs/ext_yolo26n_640/weights/last.pt", 640, mode="e2e", train=True),
    Baseline("YOLO26n-1024", DS / "runs/ext_yolo26n_1024/weights/last.pt", 1024, mode="e2e", train=True),
)


def configure_runtime():
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    sys.dont_write_bytecode = True
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["YOLO_CONFIG_DIR"] = str(DS / "runs/runtime")
    os.environ["MPLCONFIGDIR"] = str(DS / "runs/runtime/matplotlib")


def rtx_device(device_name):
    import torch

    device = torch.device(device_name)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("The isolated forward benchmark requires an RTX 5060 CUDA device")
    torch.cuda.set_device(device)
    gpu = torch.cuda.get_device_name(device)
    if "RTX 5060" not in gpu.strip().upper():
        raise RuntimeError(f"Expected an RTX 5060 CUDA device, found {gpu}")
    return device, gpu


def recorded_epochs(run_dir):
    path = run_dir / "results.csv"
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return max((int(row["epoch"].strip()) for row in csv.DictReader(stream, skipinitialspace=True)), default=0)


def keep_label_cache_in_memory(prefix, path, cache, version):
    cache["version"] = version


def reject_image_repair(path, write):
    raise OSError(f"Training image would require an in-place repair: {path}")


def train_baseline(spec, device_name):
    configure_runtime()
    from ultralytics import YOLO

    device, _ = rtx_device(device_name)
    run_dir = spec.checkpoint.parent.parent
    resume = spec.checkpoint.is_file()
    init = spec.checkpoint if resume else YOLO26N
    model = YOLO(str(init), task="detect")
    if resume and (model.ckpt.get("optimizer") is None or model.ckpt.get("epoch", -1) < 0):
        raise RuntimeError(f"Incomplete run has no optimizer state for resumption: {spec.checkpoint}")
    # Ultralytics may refresh label .cache files beside the YAML's dataset even with cache=False.
    # Reuse any valid caches and keep generated label records in memory.
    with (patch("ultralytics.data.dataset.save_dataset_cache_file", new=keep_label_cache_in_memory),
          patch("ultralytics.data.utils._replace_image", new=reject_image_repair)):
        model.train(data=str(DATASET), epochs=EPOCHS, imgsz=spec.input_size, batch=BATCH, seed=SEED,
                    device=device.index if device.index is not None else 0, workers=4,
                    project=str(run_dir.parent), name=run_dir.name, exist_ok=True, resume=resume,
                    amp=True, deterministic=True, patience=0, cache=False, save=True, val=True, plots=False)
    if not spec.checkpoint.is_file() or recorded_epochs(run_dir) != EPOCHS:
        raise RuntimeError(f"Expected a completed {EPOCHS}-epoch checkpoint at {spec.checkpoint}")


def make_detector(spec, device, predict, *, half):
    from map_yolo.stage1 import Stage1Detector
    from map_yolo.visdrone import CLASS_NAMES

    detector = Stage1Detector(spec.checkpoint, imgsz=spec.input_size, device=str(device),
                              half=half, e2e=spec.mode == "e2e")
    if detector.names != dict(enumerate(CLASS_NAMES)):
        raise ValueError(f"Unexpected VisDrone class order in {spec.checkpoint}")
    if detector.head.end2end != (spec.mode == "e2e"):
        raise ValueError(f"The requested {spec.mode} head is unavailable in {spec.checkpoint}")
    if spec.mode == "e2e":
        detector.head.max_det = predict["max_det"]
    return detector


def timing_images(test_gt, split_meta, freeze_digest):
    manifest = json.loads(TIMING_MANIFEST.read_text(encoding="utf-8"))["protocol"]
    if (manifest["annotations_sha256"], manifest["route_b_freeze_sha256"]) != (
        split_meta["annotations_sha256"], freeze_digest
    ):
        raise ValueError("The timing manifest and frozen test-dev split disagree")
    names = manifest["sampled_images"]
    images = {im["file_name"]: im for im in test_gt["images"]}
    if len(names) != 30 or len(set(names)) != 30 or not set(names) <= images.keys():
        raise ValueError("Expected 30 distinct timing images from the frozen test-dev split")
    return {"image_root": test_gt["image_root"], "images": [images[name] for name in names]}


def profile_baseline(spec, device_name, predict, cohort):
    configure_runtime()
    import numpy as np
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from benchmark_controlled_fusion_and_testdev import _decode
    from map_yolo.cuda_graph_runner import CUDAGraphCache

    device, gpu = rtx_device(device_name)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    detector = make_detector(spec, device, predict, half=True)
    model = detector.model
    graph = CUDAGraphCache()
    times = []
    shapes = Counter()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    # Graph capture and warmup occur outside the timed interval. Each interval records only replay.
    with torch.no_grad():
        for repeat in range(TIMING_REPEATS):
            images = cohort["images"] if repeat % 2 == 0 else reversed(cohort["images"])
            for image in images:
                prepared = detector.prepare(_decode(cohort, image))
                tensor = prepared.tensor.contiguous()
                if repeat == 0:
                    shapes[tuple(tensor.shape)] += 1
                entry = graph.capture(model, tuple(tensor.shape), tensor.dtype, device)
                entry.static_input.copy_(tensor)
                start.record()
                entry.graph.replay()
                stop.record()
                stop.synchronize()
                times.append(start.elapsed_time(stop))
                del prepared, tensor
        peak_reserved = torch.cuda.max_memory_reserved(device) / 2**20
        graph.clear()

        # Measure counted operations separately so FLOP profiling cannot affect the VRAM result.
        per_shape = {}
        weighted_gflops = 0.0
        for shape, count in sorted(shapes.items()):
            example = torch.zeros(shape, dtype=torch.float16, device=device)
            with FlopCounterMode(display=False) as counter:
                model(example)
            value = counter.get_total_flops() / 1e9
            if value <= 0:
                raise RuntimeError(f"No FLOPs counted for {spec.name} at {shape}")
            per_shape[f"{shape[-2]}x{shape[-1]}"] = dict(images=count, gflops=value)
            weighted_gflops += value * count
    return dict(architecture=Path(model.yaml.get("yaml_file") or "unknown").stem,
                params=sum(p.numel() for p in model.parameters()),
                gflops=weighted_gflops / sum(shapes.values()), gflops_by_shape=per_shape,
                rtx_5060_forward_p90_ms=float(np.percentile(times, 90)), peak_reserved_mib=peak_reserved,
                timing_trials=len(times), gpu=gpu, torch_version=str(torch.__version__), cuda_version=torch.version.cuda)


def evaluate_split(detector, spec, gt, meta, settings):
    from benchmark_controlled_fusion_and_testdev import _decode
    from eval_route3_fovea_p2 import score_predictions
    from run_route_b_final_benchmark import FinalQuality, FrameCache, _fusion_config, _rows

    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))
    grouped = {}
    predict = settings["predict"]
    for index, image in enumerate(gt["images"], start=1):
        pixels = _decode(gt, image)
        det = detector.detect(pixels, mode=spec.mode, conf=predict["conf"], iou=predict["iou"],
                              max_det=predict["max_det"])
        rows = _rows(det[:scorer.fusion.max_det])
        identity = image["id"]
        frame = FrameCache(pixels.shape[:2], {spec.name: rows}, {}, {}, {})
        excluded = scorer.excluded_boxes(identity, frame)
        grouped.update(scorer.grouped(identity, rows, excluded))
        if index % 200 == 0 or index == len(gt["images"]):
            print(f"  {index}/{len(gt['images'])} images", flush=True)
    result = score_predictions(scorer, grouped, meta["reference_budget"], meta["rounded_tiny_fp_budget"])
    return {label: result[key] for label, key in METRICS.items()}


def isolated(worker, *args):
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("spawn")) as executor:
        return executor.submit(worker, *args).result()


def save_summary(rows, protocol):
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "external_baselines_summary"
    csv_path, json_path = stem.with_suffix(".csv"), stem.with_suffix(".json")
    columns = [key for key in rows[0] if key != "gflops_by_shape"]
    csv_tmp, json_tmp = csv_path.with_suffix(".csv.tmp"), json_path.with_suffix(".json.tmp")
    with csv_tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    json_tmp.write_text(json.dumps(dict(protocol=protocol, rows=rows), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_tmp.replace(csv_path)
    json_tmp.replace(json_path)
    print(f"Saved {csv_path} and {json_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0", help="CUDA device for the RTX 5060")
    args = parser.parse_args()
    configure_runtime()
    import torch
    from eval_route3_fovea_p2 import load_split
    from run_route_b_final_benchmark import _check_freeze_unchanged, _validate_freeze
    from stage4_common import sha256

    specs, skipped = [], []
    for spec in BASELINES:
        if spec.checkpoint.is_file() or spec.train:
            specs.append(spec)
        elif spec.optional:
            skipped.append(str(spec.checkpoint.relative_to(ROOT)))
            print(f"Skipping {spec.name}: checkpoint absent at {spec.checkpoint}", flush=True)
        else:
            raise FileNotFoundError(spec.checkpoint)

    lock, digest, _, cohort = _validate_freeze()
    settings = dict(lock["settings"], half=False)
    splits = {}
    for split, expected in SPLIT_COUNTS.items():
        gt, meta, _ = load_split(split, cohort, digest)
        if len(gt["images"]) != expected:
            raise ValueError(f"{split} has {len(gt['images'])} images, expected {expected}")
        splits[split] = gt, meta
    timing = timing_images(*splits["test-dev"], digest)
    dataset_sha256 = sha256(DATASET)

    profiles = {}
    for spec in specs:
        trained_epochs = recorded_epochs(spec.checkpoint.parent.parent) if spec.train else None
        if spec.train and (not spec.checkpoint.is_file() or (trained_epochs is not None and trained_epochs < EPOCHS)):
            if not spec.checkpoint.is_file() and not YOLO26N.is_file():
                raise FileNotFoundError(YOLO26N)
            print(f"Training {spec.name} at {spec.input_size}px for {EPOCHS} epochs", flush=True)
            isolated(train_baseline, spec, args.device)
        if spec.train:
            print(f"Using {spec.checkpoint}", flush=True)
        print(f"Profiling {spec.name} in an isolated process", flush=True)
        checkpoint_hash = sha256(spec.checkpoint)
        profiles[spec.name] = dict(checkpoint_sha256=checkpoint_hash,
                                   **isolated(profile_baseline, spec, args.device, settings["predict"], timing))

    # Finish every isolated profile before the parent process initializes CUDA for evaluation.
    device = torch.device(args.device)
    rows = []
    for spec in specs:
        profile = profiles[spec.name]
        if sha256(spec.checkpoint) != profile["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed after profiling: {spec.checkpoint}")
        with torch.inference_mode():
            detector = make_detector(spec, device, settings["predict"], half=False)
            for split, (gt, meta) in splits.items():
                print(f"Evaluating {spec.name} on {split}", flush=True)
                measures = evaluate_split(detector, spec, gt, meta, settings)
                rows.append(dict(method=spec.name, input_size=spec.input_size, split=split,
                                 image_count=meta["image_count"], postprocess=spec.mode,
                                 checkpoint=str(spec.checkpoint.relative_to(ROOT)), **profile, **measures))
            del detector
        torch.cuda.empty_cache()
        if sha256(spec.checkpoint) != profile["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint changed during evaluation: {spec.checkpoint}")

    _check_freeze_unchanged(lock, digest)
    protocol = dict(route_b_freeze_sha256=digest, splits={split: meta for split, (_, meta) in splits.items()},
                    dataset=str(DATASET.relative_to(ROOT)), dataset_sha256=dataset_sha256,
                    yolo26n_training=dict(epochs=EPOCHS, batch=BATCH, seed=SEED), skipped_checkpoints=skipped,
                    evaluation="FinalQuality, FP32, auto-rect letterbox, frozen confidence/IoU and detection caps",
                    units="AP and recall are fractions, TinyFP is FP/image, input_size is the nominal long side in pixels",
                    timing="Batch-1 FP16 CUDA Graph forward replay, CUDA events, isolated fresh process per model",
                    params="Fused inference model with the evaluated detection head",
                    gflops="FlopCounterMode counted operations averaged over observed auto-rect shapes",
                    timing_samples=[im["file_name"] for im in timing["images"]], timing_repeats=TIMING_REPEATS,
                    timing_manifest=str(TIMING_MANIFEST.relative_to(ROOT)),
                    peak_reserved="PyTorch CUDA allocator peak from model load through replay, including capture pools")
    save_summary(rows, protocol)


if __name__ == "__main__":
    main()
