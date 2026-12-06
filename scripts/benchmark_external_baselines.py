"""Evaluate same-weight full-grid slicing and time standalone CUDA Graph FP16 runs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from run_route_b_final_benchmark import (
    AP_WINDOW_CAP,
    BASELINES,
    DATA,
    OUT,
    SPLIT_COUNTS,
    TIMING_CAP,
    TIMING_CONF,
    TIMING_REPEATS,
    TIMING_SEED,
    FinalPipeline,
    FinalQuality,
    FrameCache,
    _check_freeze_unchanged,
    _environment,
    _load_gt,
    _names_digest,
    _rows,
    _scene_set,
    _validate_freeze,
    _write_json,
    _write_table,
    image_names,
    interleaved_schedule,
    timing_files,
)
from stage4_common import image_path, imread, sha256

from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf


class Detection(TypedDict):
    xyxy: list[float]
    confidence: float
    class_id: int


Window = tuple[int, int, int, int]
Detections = Sequence[Detection]
FloatArray = NDArray[np.float64]
ForwardCall = tuple[str, str, int, tuple[int, int]]
OFFICIAL_GT = DATA / "official_val.json"
EVAL_OUTPUT = OUT / "external_baselines_official_val.json"
TIMING_OUTPUT = OUT / "external_baselines_cudagraph_timing.json"
SCOUT = BASELINES[0]
OVERLAP = 0.2
METRICS = {
    "all": ("ap50_95", "recall"),
    "tiny": ("ap50_95", "ap50", "recall", "precision", "fp_per_image"),
    "regular": ("ap50_95",),
}


@dataclass(frozen=True)
class SlicingMethod:
    name: str
    side: int
    fusion: str


SLICING_METHODS = (
    SlicingMethod("SAHI_full_320_NMS", 320, "NMS"),
    SlicingMethod("SAHI_full_320_WBF", 320, "WBF"),
    SlicingMethod("SAHI_full_320_CTCF", 320, "CTCF"),
    SlicingMethod("SAHI_full_640_NMS", 640, "NMS"),
    SlicingMethod("SAHI_full_640_WBF", 640, "WBF"),
)


def full_sahi_grid(shape: Sequence[int], side: int, overlap: float = OVERLAP) -> list[Window]:
    """Generate row-major, half-open XYXY tiles, shifting the final tile to each edge."""
    height, width = shape[:2]
    if min(height, width, side) <= 0 or not 0 <= overlap < 1:
        raise ValueError("Grid dimensions must be positive and overlap must be in [0, 1)")
    step = int(round(side * (1 - overlap)))
    if step < 1:
        raise ValueError("Overlap must leave a positive rounded step")
    tile_h, tile_w = min(side, height), min(side, width)
    bottom, right = height - tile_h, width - tile_w
    return [(x, y, x + tile_w, y + tile_h)
            for y in (*range(0, bottom, step), bottom)
            for x in (*range(0, right, step), right)]


def _iou(box: FloatArray, boxes: FloatArray, areas: FloatArray) -> FloatArray:
    size = np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2])
    intersection = np.prod(size.clip(0), axis=1)
    area = (box[2] - box[0]) * (box[3] - box[1])
    union = area + areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def fuse_sahi_nms(
    base_rows: Detections, local_lists: Sequence[Detections], *,
    iou_thr: float = 0.5, max_det: int = 500,
) -> list[Detection]:
    """Apply greedy class-wise NMS in descending score order with a global cap."""
    if max_det < 0 or not 0 <= iou_thr <= 1:
        raise ValueError("Invalid NMS IoU or detection cap")
    ranked = sorted((row for source in (base_rows, *local_lists) for row in source),
                    key=lambda row: -row["confidence"])
    if not ranked or max_det == 0:
        return []
    boxes = np.asarray([row["xyxy"] for row in ranked], dtype=np.float64)
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    classes = np.asarray([row["class_id"] for row in ranked])
    suppressed = np.zeros(len(ranked), dtype=bool)
    kept = []
    for index, row in enumerate(ranked):
        if suppressed[index]:
            continue
        kept.append(row)
        if len(kept) == max_det:
            break
        later = index + 1
        candidates = np.flatnonzero((classes[later:] == classes[index]) & ~suppressed[later:]) + later
        overlaps = _iou(boxes[index], boxes[candidates], areas[candidates])
        suppressed[candidates[overlaps > iou_thr]] = True
    return kept


def fuse_sahi_wbf(
    base_rows: Detections, local_lists: Sequence[Detections], *,
    iou_thr: float = 0.55, skip_box_thr: float = 0.001, max_det: int = 500,
    windows: Sequence[Window] | None = None,
) -> list[Detection]:
    """Cluster by class and IoU against current confidence-weighted box coordinates.

    Following Solovyev et al. (IVC, 2021), the cluster score is
    mean_score * min(len(cluster), n_covering_sources) / n_covering_sources.
    Here n_covering_sources is 1 for the full image plus the number of
    half-open windows containing the fused box center, including windows
    with zero detections. Supply one window per local source for tiled
    predictions. With windows omitted, all sources are assumed full-image.
    """
    if max_det < 0 or not 0 < iou_thr <= 1 or not 0 <= skip_box_thr <= 1:
        raise ValueError("Invalid WBF IoU, confidence threshold, or detection cap")
    if windows is not None and len(windows) != len(local_lists):
        raise ValueError("WBF windows must align with the local prediction lists")
    tiles = np.asarray(windows, dtype=np.float64).reshape(-1, 4) if windows is not None else None
    by_class: dict[int, list[Detection]] = defaultdict(list)
    for source in (base_rows, *local_lists):
        for row in source:
            if row["confidence"] >= skip_box_thr and row["confidence"] > 0:
                by_class[row["class_id"]].append(row)

    fused: list[Detection] = []
    for category, rows in by_class.items():
        rows.sort(key=lambda row: -row["confidence"])
        boxes = np.asarray([row["xyxy"] for row in rows], dtype=np.float64)
        scores = np.asarray([row["confidence"] for row in rows], dtype=np.float64)
        centers = np.empty_like(boxes)
        areas, totals = np.empty(len(rows)), np.zeros(len(rows))
        counts = np.zeros(len(rows), dtype=int)
        size = 0
        for box, score in zip(boxes, scores):
            ious = _iou(box, centers[:size], areas[:size])
            index = int(ious.argmax()) if size else 0
            if size == 0 or ious[index] < iou_thr:
                index = size
                size += 1
                centers[index] = box
            else:
                centers[index] += (box - centers[index]) * (score / (totals[index] + score))
            totals[index] += score
            counts[index] += 1
            areas[index] = np.prod(centers[index, 2:] - centers[index, :2])

        means = totals[:size] / counts[:size]
        if tiles is None:
            covering = 1 + len(local_lists)
        else:
            points = ((centers[:size, :2] + centers[:size, 2:]) / 2)[:, None, :]
            covering = 1 + ((tiles[:, :2] <= points) & (points < tiles[:, 2:])).all(axis=2).sum(axis=1)
        confidence = means * (np.minimum(counts[:size], covering) / covering)
        fused.extend(dict(xyxy=box.tolist(), confidence=float(score), class_id=category)
                     for box, score in zip(centers[:size], confidence))
    return sorted(fused, key=lambda row: -row["confidence"])[:max_det]


def load_official_gt(cohort: dict[str, Any]) -> dict[str, Any]:
    """Load the exact official_val membership verified by the final Route B runner."""
    gt = _load_gt(OFFICIAL_GT, SPLIT_COUNTS["official_val"])
    names = image_names(gt["images"])
    if (_names_digest(names) != cohort["official_names_sha256"]
            or _scene_set(names) != set(cohort["scene_ids"]["official_val"])):
        raise ValueError("Official COCO image membership disagrees with the frozen scene audit")
    return gt


def official_images(gt: dict[str, Any]) -> Iterator[tuple[int, NDArray[np.uint8]]]:
    """Read images in COCO order and check their recorded dimensions."""
    for image in gt["images"]:
        path = image_path(gt, image)
        pixels = imread(path)
        if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"Cannot decode the expected image dimensions: {path}")
        yield image["id"], pixels


def flatten_quality(quality: dict[str, Any]) -> dict[str, float]:
    return {f"{band}_{metric}": quality["bands"][band][metric]
            for band, metrics in METRICS.items() for metric in metrics}


def _scout(
    pipeline: FinalPipeline, pixels: NDArray[np.uint8],
    parts: dict[str, float] | None = None, calls: list[ForwardCall] | None = None,
) -> list[Detection]:
    cfg = pipeline.cfg
    rows, _ = pipeline.infer_frame_input(pixels, SCOUT.scout, SCOUT.size, "scout", parts, calls,
                                          cap=cfg["predict"]["max_det"])
    return _rows(rows[:cfg["base_cap"]])


def _slices(
    pipeline: FinalPipeline, pixels: NDArray[np.uint8], side: int,
    parts: dict[str, float] | None = None, calls: list[ForwardCall] | None = None,
) -> tuple[list[Window], list[list[Detection]]]:
    windows = full_sahi_grid(pixels.shape, side)
    local = []
    for x1, y1, x2, y2 in windows:
        rows, _ = pipeline.infer_frame_input(pixels[y1:y2, x1:x2], SCOUT.scout, side,
                                              "sniper", parts, calls, cap=AP_WINDOW_CAP)
        local.append(_rows(rows, dx=x1, dy=y1))
    return windows, local


def _fuse(
    method: SlicingMethod, base: Detections, local: Sequence[Detections],
    windows: Sequence[Window], shape: tuple[int, int], config: FusionConfig,
) -> list[Detection]:
    if method.fusion == "NMS":
        return fuse_sahi_nms(base, local, max_det=config.max_det)
    if method.fusion == "WBF":
        return fuse_sahi_wbf(base, local, windows=windows, max_det=config.max_det)
    budget = len(windows)
    # Apply the frozen four-window calibration to the full-grid budget.
    tau = (config.tau_by_budget or {}).get(4, 0.2)
    config = replace(config, tau_by_budget={budget: tau})
    return fuse_ctcf(base, local, windows, shape, budget=budget, config=config)


def _evaluate(
    settings: dict[str, Any], cohort: dict[str, Any], config: FusionConfig,
) -> dict[str, Any]:
    gt = load_official_gt(cohort)
    pipeline = FinalPipeline(settings)
    scorer = FinalQuality(gt, settings, pipeline.fusion)
    grouped: dict[str, dict] = defaultdict(dict)
    window_totals: Counter[int] = Counter()
    for index, (identity, pixels) in enumerate(official_images(gt), 1):
        base = _scout(pipeline, pixels)
        shape = pixels.shape[:2]
        sliced = {side: _slices(pipeline, pixels, side) for side in (320, 640)}
        fused = {}
        for method in SLICING_METHODS:
            windows, local = sliced[method.side]
            fused[method.name] = _fuse(method, base, local, windows, shape, config)
        # WBF can move box coordinates, so compute ignores from the fused boxes.
        excluded = scorer.excluded_boxes(identity, FrameCache(shape, fused, {}, {}, {}))
        for name, rows in fused.items():
            grouped[name].update(scorer.grouped(identity, rows, excluded))
        for side, (windows, _) in sliced.items():
            window_totals[side] += len(windows)
        if index % 25 == 0 or index == len(gt["images"]):
            print(f"Sliced {index}/{len(gt['images'])} official_val images", flush=True)
    return dict(
        split="official_val", images=len(gt["images"]), annotations_sha256=sha256(OFFICIAL_GT),
        environment=_environment(pipeline),
        conf=settings["predict"]["conf"], base_max_det=settings["base_cap"], max_det=config.max_det,
        rows=[dict(method=method.name, **flatten_quality(scorer.summary(grouped.pop(method.name))),
                   mean_windows=window_totals[method.side] / len(gt["images"]))
              for method in SLICING_METHODS],
    )


def _time(
    settings: dict[str, Any], files: Sequence[Path], config: FusionConfig,
) -> dict[str, Any]:
    from benchmark_route_b_cudagraph import CUDAGraphPipeline

    predict = dict(settings["predict"], conf=TIMING_CONF, max_det=TIMING_CAP)
    pipeline = CUDAGraphPipeline(dict(settings, half=True, predict=predict, base_cap=TIMING_CAP))
    config = replace(config, max_det=TIMING_CAP)
    cuda = pipeline.torch.cuda
    for path in files:
        pixels = imread(path)
        if pixels is None:
            raise OSError(f"Cannot decode {path}")
        _scout(pipeline, pixels)
        for side in (320, 640):
            _slices(pipeline, pixels, side)
    pipeline.sync()
    captures = pipeline.graph_cache.size

    def measure(path: Path, method: SlicingMethod) -> tuple[dict[str, Any], Counter[ForwardCall]]:
        pipeline.sync()
        cuda.reset_peak_memory_stats(pipeline.device)
        start = perf_counter()
        pixels = imread(path)
        decoded = perf_counter()
        if pixels is None:
            raise OSError(f"Cannot decode {path}")
        parts = defaultdict(float, decode_ms=(decoded - start) * 1000)
        calls: list[ForwardCall] = []
        base = _scout(pipeline, pixels, parts, calls)
        windows, local = _slices(pipeline, pixels, method.side, parts, calls)
        fusion_start = perf_counter()
        fused = _fuse(method, base, local, windows, pixels.shape[:2], config)
        detections = [row for row in fused if row["confidence"] >= TIMING_CONF]
        parts["fusion_ms"] = (perf_counter() - fusion_start) * 1000
        pipeline.sync()
        end = perf_counter()
        parts["compute_ms"] = (end - decoded) * 1000
        parts["gpu_forward_ms"] = parts["scout_forward_ms"] + parts["sniper_forward_ms"]
        peak = cuda.max_memory_allocated(pipeline.device) / 2**20
        return dict(image=path.name, e2e_ms=(end - start) * 1000, stages=dict(parts),
                    detections=len(detections), windows=len(windows), peak_allocated_mib=peak), Counter(calls)

    for path in files[:settings["warmup"]]:
        for method in SLICING_METHODS:
            measure(path, method)
    trials: dict[str, list[dict]] = defaultdict(list)
    traces: dict[str, list[Counter[ForwardCall]]] = defaultdict(list)
    for repeat, image_index, path, methods in interleaved_schedule(files, SLICING_METHODS):
        for position, method in enumerate(methods):
            sample, trace = measure(path, method)
            trials[method.name].append(dict(sample, repeat=repeat, image_index=image_index, position=position))
            traces[method.name].append(trace)
    if pipeline.graph_cache.size != captures:
        raise RuntimeError("A CUDA Graph was captured after the pre-capture pass")

    rows = []
    for method in SLICING_METHODS:
        samples = trials[method.name]
        summary = pipeline.summarize([dict(s["stages"], e2e_ms=s["e2e_ms"]) for s in samples],
                                     traces[method.name])
        stages = summary["stage_ms"]
        rows.append(dict(method=method.name, precision="FP16", median_ms=summary["median_ms"],
                         compute_median_ms=stages["compute_ms"]["median"],
                         gpu_forward_median_ms=stages["gpu_forward_ms"]["median"],
                         gflops=summary["gflops"], peak_allocated_mib=max(s["peak_allocated_mib"] for s in samples),
                         mean_windows=float(np.mean([s["windows"] for s in samples]))))
    return dict(backend="pytorch_cuda_graph", precision="FP16", split="official_val_images",
                seed=TIMING_SEED, repeats=TIMING_REPEATS, images=[path.name for path in files],
                environment=_environment(pipeline), graphs_captured=captures,
                total_capture_ms=pipeline.graph_cache.total_capture_ms(), conf=TIMING_CONF,
                base_max_det=TIMING_CAP, max_det=TIMING_CAP, e2e_includes_decode=True,
                peak_memory_includes_resident_weights_and_graphs=True, rows=rows, trials=dict(trials))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("eval", "timing", "all"), default="all")
    parser.add_argument("--official-image-root", type=Path, help="Override the timing image directory")
    args = parser.parse_args()
    lock, digest, configs, cohort = _validate_freeze()
    settings = lock["settings"]
    config = configs[lock["selected_by_sniper"][SCOUT.scout]["method"]]
    tau = (config.tau_by_budget or {}).get(4, 0.2)
    metadata = dict(frozen_sha256=digest, weights_sha256=settings["weights_sha256"][SCOUT.scout],
                    scout=asdict(SCOUT), methods=[asdict(method) for method in SLICING_METHODS],
                    overlap=OVERLAP, window_max_det=AP_WINDOW_CAP, ctcf_reference=asdict(config),
                    ctcf_full_grid_tau=tau, nms_iou=0.5, wbf_iou=0.55, wbf_skip_box_thr=0.001)
    if args.stage in ("eval", "all"):
        report = _evaluate(settings, cohort, config)
        _check_freeze_unchanged(lock, digest)
        _write_json(EVAL_OUTPUT, dict(metadata, **report))
        _write_table(EVAL_OUTPUT.with_suffix(".csv"), report["rows"])
        print(f"Wrote {EVAL_OUTPUT} and its CSV", flush=True)
    if args.stage in ("timing", "all"):
        root = args.official_image_root or Path(cohort["official_image_root"])
        report = _time(settings, timing_files(root, cohort), config)
        _check_freeze_unchanged(lock, digest)
        _write_json(TIMING_OUTPUT, dict(metadata, **report))
        _write_table(TIMING_OUTPUT.with_suffix(".csv"), report["rows"])
        print(f"Wrote {TIMING_OUTPUT} and its CSV", flush=True)


if __name__ == "__main__":
    main()
