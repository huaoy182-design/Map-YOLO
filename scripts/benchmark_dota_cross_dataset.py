"""Evaluate the frozen VisDrone models on native DOTA-v1.0 validation images."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from stage4_common import ROOT, imread, read_json
from benchmark_external_baselines import Detection, ForwardCall, Window, full_sahi_grid, fuse_sahi_nms
from benchmark_route_b_cudagraph import CUDAGraphPipeline
from run_route_b_final_benchmark import (
    AP_WINDOW_CAP,
    BASELINES,
    GRID,
    ROUTES,
    TIMING_SEED,
    FinalPipeline,
    Method,
    _check_freeze_unchanged,
    _environment,
    _rows,
    _validate_freeze,
    _write_json,
    _write_table,
)

from map_yolo.benchmark_windows import sahi_windows
from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.visdrone import CLASS_NAMES


DATA_ROOT = Path(r"E:\论文\DOTAv1\DOTAv1")
OUTPUT = ROOT / "runs/route_b/cross_dataset_dota/dota_2k4k_summary.json"
EXPECTED_COUNTS = (57, 4759, 2390)
DOTA_VEHICLES = frozenset({9, 10})
VISDRONE_VEHICLES = frozenset(CLASS_NAMES.index(name) for name in ("car", "van", "truck", "bus"))
TINY_AREA = 32.0**2
SCORE_THRESHOLD = 0.25
AP_IOUS = np.linspace(0.50, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)
TIMING_IMAGES, TIMING_REPEATS = 15, 2

FULL_640 = replace(BASELINES[1], name="Full_640")
FULL_1280 = replace(BASELINES[2], name="Full_1280")
GRID4 = replace(GRID, name="SAHI_grid4_pack672_T0")
RB7 = replace(ROUTES[6], name="RB7_K4_pack672_SniperNWD")
RB8 = replace(ROUTES[7], name="RB8_K4_pack960_SniperNWD")
RB8_K8 = replace(RB8, name="RB8_K8_2xpack960_SniperNWD")
RB8_C640_K4 = replace(RB8, name="RB8_crop640_K4_pack960_SniperNWD")
RB8_C640_K8 = replace(RB8, name="RB8_crop640_K8_2xpack960_SniperNWD")
FULL_SAHI = Method("SAHI_full_640_NMS", size=640)
METHODS = (FULL_640, FULL_1280, GRID4, RB7, RB8, RB8_K8, RB8_C640_K4, RB8_C640_K8, FULL_SAHI)

Box = tuple[float, float, float, float]
FloatArray = NDArray[np.float64]
Pixels = NDArray[np.uint8]
MetricRow = dict[str, float | int]


@dataclass(frozen=True)
class DotaImage:
    path: Path
    shape: tuple[int, int]
    boxes: FloatArray


def obb_to_hbb(line: str, width: int, height: int) -> Box | None:
    fields = line.split()
    if not fields or int(fields[0]) not in DOTA_VEHICLES:
        return None
    coords = tuple(map(float, fields[1:]))
    if len(coords) != 8 or not all(map(isfinite, coords)):
        raise ValueError("Expected eight finite coordinates for a DOTA vehicle OBB")
    xs, ys = coords[::2], coords[1::2]
    x1 = max(0.0, min(width, min(xs) * width))
    y1 = max(0.0, min(height, min(ys) * height))
    x2 = max(0.0, min(width, max(xs) * width))
    y2 = max(0.0, min(height, max(ys) * height))
    return (x1, y1, x2, y2) if x1 < x2 and y1 < y2 else None


def load_cohort(root: Path) -> list[DotaImage]:
    cohort = []
    for path in sorted((root / "images/val").iterdir()):
        if path.suffix.lower() not in {".jpg", ".png"}:
            continue
        with Image.open(path) as image:
            width, height = image.size
        if not 1600 <= max(width, height) <= 4500:
            continue
        label = root / "labels/val" / f"{path.stem}.txt"
        boxes = []
        for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
            try:
                box = obb_to_hbb(line, width, height)
            except ValueError as error:
                raise ValueError(f"{label}:{number}: {error}") from error
            if box is not None:
                boxes.append(box)
        if boxes:
            cohort.append(DotaImage(path, (height, width), np.asarray(boxes, dtype=np.float64)))
    counts = (len(cohort), sum(len(item.boxes) for item in cohort),
              sum(int(np.count_nonzero(_areas(item.boxes) <= TINY_AREA)) for item in cohort))
    if counts != EXPECTED_COUNTS:
        raise ValueError(f"DOTA cohort (images, vehicles, tiny vehicles) is {counts}, expected {EXPECTED_COUNTS}")
    return cohort


def remap_vehicles(rows: Sequence[Detection]) -> list[Detection]:
    return [dict(xyxy=list(row["xyxy"]), confidence=row["confidence"], class_id=0)
            for row in rows if row["class_id"] in VISDRONE_VEHICLES]


def _boxes(boxes: Sequence[Box] | FloatArray) -> FloatArray:
    return np.asarray(boxes, dtype=np.float64).reshape(-1, 4)


def _areas(boxes: FloatArray) -> FloatArray:
    return np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)


def _intersection(a: FloatArray, b: FloatArray) -> FloatArray:
    size = np.minimum(a[:, None, 2:], b[:, 2:]) - np.maximum(a[:, None, :2], b[:, :2])
    return np.prod(size.clip(0), axis=2)


class ImageMatches:
    """Cache native-pixel IoUs for score-ordered, one-to-one matching."""

    def __init__(self, rows: Sequence[Detection], truth: Sequence[Box] | FloatArray) -> None:
        ranked = sorted(rows, key=lambda row: -row["confidence"])
        self.scores = np.asarray([row["confidence"] for row in ranked], dtype=np.float64)
        predicted = np.asarray([row["xyxy"] for row in ranked], dtype=np.float64).reshape(-1, 4)
        targets = _boxes(truth)
        pred_area, gt_area = _areas(predicted), _areas(targets)
        intersection = _intersection(predicted, targets)
        union = pred_area[:, None] + gt_area - intersection
        self.iou = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
        self.pred_tiny = pred_area <= TINY_AREA
        self.gt_tiny = gt_area <= TINY_AREA

    def match(self, threshold: float, *, tiny: bool = False) -> tuple[NDArray[np.int8], NDArray[np.bool_]]:
        # Outcomes are 1 for TP, 0 for FP and -1 for ignored detections.
        outcomes = np.zeros(len(self.scores), dtype=np.int8)
        used = np.zeros(len(self.gt_tiny), dtype=bool)
        ignored_gt = ~self.gt_tiny if tiny else np.zeros_like(used)
        if tiny:
            outcomes[~self.pred_tiny] = -1
        for index, overlaps in enumerate(self.iou):
            candidates = np.flatnonzero((overlaps >= threshold) & ~used)
            if not candidates.size:
                continue
            # COCO matches eligible GT first, then out-of-band GT for ignore handling.
            eligible = candidates[~ignored_gt[candidates]]
            pool = (eligible if eligible.size else candidates)[::-1]
            target = pool[np.argmax(overlaps[pool])]
            used[target] = True
            outcomes[index] = -1 if ignored_gt[target] else 1
        return outcomes, used


def _ap_101(outcomes: NDArray[np.int8], gt_count: int) -> float:
    kept = outcomes[outcomes >= 0]
    if not gt_count or not kept.size:
        return 0.0
    tp = np.cumsum(kept)
    recall = tp / gt_count
    precision = tp / np.arange(1, len(tp) + 1)
    envelope = np.maximum.accumulate(precision[::-1])[::-1]
    indices = np.searchsorted(recall, RECALL_POINTS)
    return float(np.append(envelope, 0.0)[indices].mean())


def evaluate_vehicles(
    predictions: Sequence[Sequence[Detection]], ground_truth: Sequence[Sequence[Box] | FloatArray],
) -> MetricRow:
    """Compute pooled single-class AP and the frozen confidence working point."""
    if len(predictions) != len(ground_truth) or not ground_truth:
        raise ValueError("Expected one prediction list per image and at least one image")
    images = [ImageMatches(rows, truth) for rows, truth in zip(predictions, ground_truth)]
    scores = np.concatenate([image.scores for image in images])
    rank = np.argsort(-scores, kind="stable")
    working = scores[rank] >= SCORE_THRESHOLD
    metrics: MetricRow = {}
    for band in ("all", "tiny"):
        tiny = band == "tiny"
        gt_count = sum(int(image.gt_tiny.sum()) if tiny else len(image.gt_tiny) for image in images)
        aps = []
        for threshold in AP_IOUS:
            outcomes = np.concatenate([image.match(threshold, tiny=tiny)[0] for image in images])[rank]
            aps.append(_ap_101(outcomes, gt_count))
            if threshold == AP_IOUS[0]:
                point = outcomes[working]
                tp, fp = int(np.count_nonzero(point == 1)), int(np.count_nonzero(point == 0))
                metrics.update({
                    f"{band}_recall": tp / gt_count if gt_count else 0.0,
                    f"{band}_precision": tp / (tp + fp) if tp + fp else 0.0,
                    f"{band}_fp_per_image": fp / len(images),
                })
        metrics.update({f"{band}_ap50": aps[0], f"{band}_ap50_95": float(np.mean(aps))})
        if tiny:
            metrics["tiny_gt_count"] = gt_count
    return metrics


class DotaPipeline(FinalPipeline):
    def _select(
        self, method: Method, shape: tuple[int, int], rows: NDArray[np.floating],
        p_obj: NDArray[np.floating], boxes: NDArray[np.floating], reference_side: NDArray[np.floating],
        residual: NDArray[np.floating] | None, profile: dict[str, float] | None,
    ) -> list[Window]:
        windows = super()._select(method, shape, rows, p_obj, boxes, reference_side, residual, profile)
        if method != RB8_K8 or len(windows) == 8:
            return windows
        # Extend the standard SAHI fallback prefix to allow for duplicates with P3 windows.
        grid, _ = sahi_windows(shape, side=self.cfg["crop_side"], overlap=self.cfg["sahi_overlap"],
                               budget=8 + len(windows))
        return list(dict.fromkeys((*windows, *grid)))[:8]

    def _crop_predictions(
        self, image: Pixels, method: Method, windows: Sequence[Window],
        profile: dict[str, float] | None, calls: list[ForwardCall] | None,
    ) -> list[list[Detection]]:
        if method == RB8_K8 and len(windows) != 8:
            raise ValueError(f"{method.name} requires eight windows, got {len(windows)}")
        crop_predictions = super()._crop_predictions
        return [rows for start in range(0, len(windows), 4)
                for rows in crop_predictions(image, method, windows[start:start + 4], profile, calls)]


class DotaGraphPipeline(CUDAGraphPipeline, DotaPipeline):
    """Use the existing graph forwards with DOTA's two-canvas route."""


@dataclass
class ImagePrediction:
    rows: list[Detection]
    windows: Sequence[Window] = ()


class Benchmark:
    def __init__(self, pipeline: DotaPipeline, configs: dict[str, FusionConfig]) -> None:
        self.pipeline = pipeline
        self.k8 = copy(pipeline)
        self.k8.cfg = dict(pipeline.cfg, budget=8)
        self.c640_k4 = copy(pipeline)
        self.c640_k4.cfg = dict(pipeline.cfg, crop_side=640, budget=4)
        self.c640_k8 = copy(pipeline)
        self.c640_k8.cfg = dict(pipeline.cfg, crop_side=640, budget=8)
        self.configs = configs

    def predict(
        self, pixels: Pixels, methods: Sequence[Method],
        profile: dict[str, float] | None = None, calls: list[ForwardCall] | None = None,
    ) -> tuple[dict[str, ImagePrediction], list[Detection]]:
        pipeline = self.pipeline
        special = (RB8_K8, RB8_C640_K4, RB8_C640_K8, FULL_SAHI)
        regular = tuple(method for method in methods if method not in special)
        results: dict[str, ImagePrediction] = {}
        scouts: list[Detection] = []
        if regular:
            frame = pipeline.frame(pixels, regular, profile, calls)
            scouts = frame.scouts.get("T0_640", [])
            for method in regular:
                rows = frame.fuse(method, self.configs.get(method.name))
                results[method.name] = ImagePrediction(remap_vehicles(rows), frame.windows.get(method.name, ()))
        for custom_method, custom_pipe, budget in (
            (RB8_K8, self.k8, 8),
            (RB8_C640_K4, self.c640_k4, 4),
            (RB8_C640_K8, self.c640_k8, 8),
        ):
            if custom_method in methods:
                frame = custom_pipe.frame(pixels, (custom_method,), profile, calls)
                windows = frame.windows[custom_method.name]
                rows = fuse_ctcf(frame.scouts[custom_method.scout], frame.local[custom_method.name], windows,
                                 frame.shape, budget=budget, config=self.configs[custom_method.name])
                results[custom_method.name] = ImagePrediction(remap_vehicles(rows), windows)
        if FULL_SAHI in methods:
            windows = full_sahi_grid(pixels.shape, side=640, overlap=0.2)
            local = []
            for x1, y1, x2, y2 in windows:
                rows, _ = pipeline.infer_frame_input(pixels[y1:y2, x1:x2], FULL_SAHI.scout, FULL_SAHI.size,
                                                     "tile", profile, calls, cap=AP_WINDOW_CAP)
                local.append(_rows(rows, dx=x1, dy=y1))
            rows = fuse_sahi_nms([], local, max_det=pipeline.fusion.max_det)
            results[FULL_SAHI.name] = ImagePrediction(remap_vehicles(rows), windows)
        return results, scouts


def _decode(item: DotaImage) -> Pixels:
    pixels = imread(item.path)
    if pixels is None or pixels.shape[:2] != item.shape:
        raise OSError(f"Cannot decode {item.path} at its native dimensions {item.shape}")
    return pixels


def evaluate_cohort(benchmark: Benchmark, cohort: Sequence[DotaImage]) -> tuple[list[dict[str, Any]], int]:
    predictions: dict[str, list[list[Detection]]] = defaultdict(list)
    window_counts: Counter[str] = Counter()
    covered_counts: Counter[str] = Counter()
    missed_count = 0
    for index, item in enumerate(cohort, 1):
        results, scout = benchmark.predict(_decode(item), METHODS)
        working = [row for row in remap_vehicles(scout) if row["confidence"] >= SCORE_THRESHOLD]
        match = ImageMatches(working, item.boxes)
        _, hits = match.match(AP_IOUS[0])
        missed = item.boxes[match.gt_tiny & ~hits]
        missed_count += len(missed)
        for name, result in results.items():
            predictions[name].append(result.rows)
            window_counts[name] += len(result.windows)
            if len(missed) and result.windows:
                windows = np.asarray(result.windows, dtype=np.float64)
                overlap = _intersection(missed, windows)
                covered_counts[name] += int(np.count_nonzero(overlap.max(axis=1) >= 0.5 * _areas(missed)))
        print(f"Evaluated DOTA image {index}/{len(cohort)}: {item.path.name}", flush=True)
    truth = [item.boxes for item in cohort]
    rows = [dict(method=method.name, **evaluate_vehicles(predictions[method.name], truth),
                 mean_windows=window_counts[method.name] / len(cohort),
                 missed_tiny_coverage=covered_counts[method.name] / missed_count if missed_count else None)
            for method in METHODS]
    return rows, missed_count


def _measure(
    pipeline: DotaPipeline, configs: dict[str, FusionConfig], sample: Sequence[DotaImage],
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    benchmark = Benchmark(pipeline, configs)
    cache = pipeline.graph_cache if isinstance(pipeline, DotaGraphPipeline) else None
    samples: dict[str, list[dict[str, float]]] = defaultdict(list)
    traces: dict[str, list[Counter[ForwardCall]]] = defaultdict(list)
    captures = 0
    for index, item in enumerate(sample):
        try:
            # Pre-capture only the current image's network shapes to bound graph memory.
            pixels = _decode(item)
            for method in METHODS:
                calls: list[ForwardCall] = []
                benchmark.predict(pixels, (method,), defaultdict(float), calls)
                traces[method.name].append(Counter(calls))
            del pixels
            captured = cache.size if cache is not None else 0
            for repeat in range(TIMING_REPEATS):
                order = METHODS[::-1] if (index + repeat) % 2 else METHODS
                for method in order:
                    pipeline.sync()
                    start = perf_counter()
                    pixels = _decode(item)
                    decoded = perf_counter()
                    benchmark.predict(pixels, (method,))
                    pipeline.sync()
                    end = perf_counter()
                    samples[method.name].append(dict(e2e_ms=(end - start) * 1000,
                                                     compute_ms=(end - decoded) * 1000))
                    del pixels
            if cache is not None and cache.size != captured:
                raise RuntimeError("A CUDA Graph was captured during a timed trial")
            captures += captured
        finally:
            if cache is not None:
                cache.clear()

    results = {}
    for method in METHODS:
        name = method.name
        trials = samples[name]
        summary = pipeline.summarize(trials, traces[name])
        results[name] = dict(e2e_median_ms=summary["median_ms"], gflops=summary["gflops"],
                             compute_median_ms=median(row["compute_ms"] for row in trials))
    metadata = dict(backend="pytorch_cuda_graph" if cache is not None else "pytorch_eager",
                    graphs_captured=captures, capture_scope="per_image" if cache is not None else None,
                    environment=_environment(pipeline))
    return results, metadata


def time_cohort(
    settings: dict[str, Any], configs: dict[str, FusionConfig], cohort: Sequence[DotaImage],
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    sample = sorted(random.Random(TIMING_SEED).sample(list(cohort), TIMING_IMAGES), key=lambda item: item.path)
    timing_settings = dict(settings, half=True)
    fallback_reason = None
    try:
        results, metadata = _measure(DotaGraphPipeline(timing_settings), configs, sample)
    except RuntimeError as error:
        fallback_reason = str(error)
    if fallback_reason is not None:
        print(f"CUDA Graph timing failed. Retiming in eager FP16. {fallback_reason}", flush=True)
        import torch

        with torch.cuda.device(settings["device"]):
            torch.cuda.empty_cache()
        results, metadata = _measure(DotaPipeline(timing_settings), configs, sample)
    metadata.update(precision="FP16", seed=TIMING_SEED, repeats=TIMING_REPEATS,
                    images=[item.path.name for item in sample], fallback_reason=fallback_reason,
                    e2e_includes_decode=True, compute_excludes_decode=True)
    return results, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()

    lock, digest, frozen_configs, _ = _validate_freeze()
    settings = lock["settings"]
    manifest_path = (ROOT / settings["weights"]["SniperNWD"]).parents[1] / "training_manifest.json"
    manifest = read_json(manifest_path)
    checksums = settings["weights_sha256"]
    if (manifest["ultralytics_args"]["seed"] != 42 or manifest["checkpoint_sha256"] != checksums["SniperNWD"]
            or manifest["init_sha256"] != checksums["T0_640"]):
        raise ValueError("The frozen SniperNWD must be the seed-42 checkpoint initialized from frozen T0_640")
    if VISDRONE_VEHICLES != {3, 4, 5, 8} or settings["crop_side"] != 320 or settings["budget"] != 4:
        raise ValueError("Unexpected VisDrone class order or frozen Route B crop settings")
    configs = {GRID4.name: frozen_configs[GRID.name], RB7.name: frozen_configs[ROUTES[6].name],
               RB8.name: frozen_configs[ROUTES[7].name]}
    k8_tau = dict(configs[RB8.name].tau_by_budget or {})
    k8_tau[8] = 0.2
    configs[RB8_K8.name] = replace(configs[RB8.name], tau_by_budget=k8_tau)
    configs[RB8_C640_K4.name] = configs[RB8.name]
    configs[RB8_C640_K8.name] = replace(configs[RB8.name], tau_by_budget=k8_tau)
    cohort = load_cohort(args.dataset_root)
    pipeline = DotaPipeline(settings)
    quality_environment = _environment(pipeline)
    rows, missed_count = evaluate_cohort(Benchmark(pipeline, configs), cohort)
    del pipeline

    timing, metadata = time_cohort(settings, configs, cohort)
    for row in rows:
        row.update(timing[row["method"]])
    _check_freeze_unchanged(lock, digest)
    report = dict(dataset="DOTA-v1.0 val", image_count=len(cohort), images=[item.path.name for item in cohort],
                  vehicle_gt_count=EXPECTED_COUNTS[1], tiny_gt_count=EXPECTED_COUNTS[2], tiny_max_side_px=32.0,
                  source_vehicle_ids=sorted(VISDRONE_VEHICLES), target_vehicle_ids=sorted(DOTA_VEHICLES),
                  frozen_sha256=digest, weights_sha256={name: checksums[name] for name in ("T0_640", "SniperNWD")},
                  sniper_seed=42, quality_environment=quality_environment, work_conf=SCORE_THRESHOLD,
                  work_iou=float(AP_IOUS[0]), ap_ious=AP_IOUS.tolist(), k8_tau_by_budget=k8_tau,
                  coverage_scout="T0_640@512",
                  scout_missed_tiny_count=missed_count, coverage_min_target_fraction=0.5, timing=metadata, rows=rows)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    _write_json(OUTPUT, report)
    _write_table(OUTPUT.with_suffix(".csv"), rows)
    print(f"Wrote {OUTPUT} and {OUTPUT.with_suffix('.csv')}", flush=True)


if __name__ == "__main__":
    main()
