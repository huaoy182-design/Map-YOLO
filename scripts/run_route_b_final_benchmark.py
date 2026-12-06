"""Calibrate Route B on clean_100, confirm the freeze, and time paired deployment runs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict, dataclass, replace
from io import StringIO
from itertools import combinations, product
from pathlib import Path
from time import perf_counter

import numpy as np

from stage4_common import DATA, ROOT, image_path, imread, read_json, sha256
from study_route_b_priors_and_packing import (
    BANDS, RANGES, TILES, Pipeline, Quality, _fusion_config, _load_gt, _rows,
    _selection_settings, _write_json,
)

from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import fuse_ctcf
from map_yolo.multires_sampling import make_response, select_windows
from map_yolo.scale_metrics import _ap_stats, _evaluate, _object_matches
from map_yolo.semantic_prior import build_prior, extract_p3_probs, p3_heatmaps, select_cluster_windows
from map_yolo.stage1_interface import draw_mask
from map_yolo.visdrone import effective_scales, scene_id
from map_yolo.visdrone_metrics import _ignore_integral, _in_ignore_region


OUT = ROOT / "runs/route_b/final"
FROZEN = OUT / "frozen-route-b-final.json"
SELECTION = OUT / "clean_100_ablation.json"
OFFICIAL = OUT / "official_val_summary.json"
TIMING = OUT / "paired_timing.json"
DEFAULT_SNIPER = ROOT / "runs/route_b/sniper_training/T0_640_sniper_416/weights/last.pt"
ANNOTATION_KEYS = ("annotations", "ignored_regions", "ignored_annotations", "other_annotations")
SPLIT_COUNTS = {"development": 50, "parameters": 50, "clean_100": 100, "official_val": 548}
SCENE_COUNTS = {"clean_100": 26, "official_val": 76}
CALIBRATION_GRID = dict(tau_4=(0.20, 0.25, 0.30, 0.36), temperature=(1.0, 1.35),
                        regular_factor=(0.4, 0.7, 1.0), eta=(0.5, 1.0))
MAX_REGULAR_DROP = 0.0015
AP_CONF, AP_SCOUT_CAP, AP_CANVAS_CAP, AP_WINDOW_CAP = 0.001, 1000, 600, 150
TIMING_CONF, TIMING_CAP, TIMING_SEED, TIMING_IMAGES, TIMING_REPEATS = 0.05, 300, 42, 30, 2


@dataclass(frozen=True)
class Method:
    name: str
    scout: str = "T0_640"
    size: int = 512
    selector: str | None = None
    mode: str | None = None
    sniper: str | None = None


def _route(name, selector, mode, sniper="T0_640", scout="T0_640"):
    return Method(name, scout=scout, selector=selector, mode=mode, sniper=sniper)


BASELINES = (Method("B0_T0_640@512"), Method("B1_T0_640@640", size=640),
             Method("B2_T0_640@1280", size=1280))
GRID = _route("B3_SAHI_grid4_pack672_T0", "sahi_grid4", "packed_672_native")
ROUTES = (
    _route("RB1_res_peak_pack672_T0", "residual_peak", "packed_672_native"),
    _route("RB2_p3_cluster_pack640_T0", "p3_cluster", "packed_640_fast"),
    _route("RB3_p3_cluster_pack672_T0", "p3_cluster", "packed_672_native"),
    _route("RB4_p3_cluster_pack960_T0", "p3_cluster", "packed_960_zoom"),
    _route("RB5_hybrid_cluster_pack960_T0", "hybrid_cluster", "packed_960_zoom"),
    _route("RB6_p3_cluster_pack640_SniperNWD", "p3_cluster", "packed_640_fast", "SniperNWD"),
    _route("RB7_p3_cluster_pack672_SniperNWD", "p3_cluster", "packed_672_native", "SniperNWD"),
    _route("RB8_p3_cluster_pack960_SniperNWD", "p3_cluster", "packed_960_zoom", "SniperNWD"),
    _route("RB9_hybrid_cluster_pack960_SniperNWD", "hybrid_cluster", "packed_960_zoom", "SniperNWD"),
    _route("RB10_T10scout_p3_cluster_pack960_SniperNWD", "p3_cluster", "packed_960_zoom", "SniperNWD", "T10"),
)
METHODS = (*BASELINES, GRID, *ROUTES)
WATERFALL_METHODS = tuple(ROUTES[i] for i in (2, 3, 6, 7))
SEQUENTIAL = replace(ROUTES[5], name="seq_4x640", mode="sequential_4x640")
TIMED_METHODS = (*BASELINES, *ROUTES[5:8], SEQUENTIAL)


def image_names(rows, expected=None):
    names = set()
    for row in rows:
        name = row["file_name"]
        if Path(name).name != name or name in names or row["scene_id"] != scene_id(name):
            raise ValueError(f"Invalid or duplicate VisDrone image record: {row}")
        names.add(name)
    if not names or (expected is not None and len(names) != expected):
        raise ValueError(f"Expected {expected} unique VisDrone images, found {len(names)}")
    return names


def merge_clean_100(development, parameters):
    """Merge the two COCO cohorts and re-index every image and annotation table."""
    if (development["image_root"] != parameters["image_root"]
            or development["categories"] != parameters["categories"]):
        raise ValueError("Clean-100 inputs must have a common image root and category mapping")
    merged = {**development, "images": [], **{key: [] for key in ANNOTATION_KEYS}}
    next_annotation = 1
    for split in (development, parameters):
        ids = {}
        for image in split["images"]:
            old_id = image["id"]
            if type(old_id) is not int or old_id in ids:
                raise ValueError(f"Invalid or duplicate source image ID: {old_id}")
            ids[old_id] = len(merged["images"]) + 1
            merged["images"].append({**image, "id": ids[old_id]})
        for key in ANNOTATION_KEYS:
            for annotation in split.get(key, ()):
                source = annotation["image_id"]
                if type(source) is not int or source not in ids:
                    raise ValueError(f"{key} references an unknown source image ID: {source}")
                merged[key].append({**annotation, "id": next_annotation, "image_id": ids[source]})
                next_annotation += 1
    image_names(merged["images"])
    return merged


def assert_scene_disjoint(**cohorts):
    overlaps = {f"{a}/{b}": sorted(scenes_a & scenes_b)
                for (a, scenes_a), (b, scenes_b) in combinations(cohorts.items(), 2)
                if scenes_a & scenes_b}
    if overlaps:
        detail = ", ".join(f"{pair}: {', '.join(scenes)}" for pair, scenes in overlaps.items())
        raise ValueError(f"VisDrone scene leakage: {detail}")


def _scene_set(names):
    return {scene_id(name) for name in names}


def _names_digest(names):
    return hashlib.sha256("\n".join(sorted(names)).encode("utf-8")).hexdigest()


def _split_members(splits, key):
    entry = splits[key]
    names = image_names([dict(file_name=name, scene_id=scene_id(name)) for name in entry["files"]],
                        SPLIT_COUNTS.get(key))
    if _scene_set(names) != set(entry["groups"]):
        raise ValueError(f"Stage 3 manifest scene metadata disagrees with {key} filenames")
    return names


def _sniper_provenance(checkpoint, checksum, initializer_checksum):
    training_path = checkpoint.parent.parent / "training_manifest.json"
    training = read_json(training_path)
    if (training["schema_version"] != 1 or training["checkpoint_sha256"] != checksum
            or training["init_sha256"] != initializer_checksum):
        raise ValueError("Sniper training manifest must identify the requested checkpoint and T0_640 initializer")
    preparation_path = (ROOT / training["dataset"]).parent / "prepare_manifest.json"
    if sha256(preparation_path) != training["prepare_manifest_sha256"]:
        raise ValueError("Sniper crop manifest differs from the dataset used in training")
    preparation = read_json(preparation_path)
    if preparation["schema_version"] != 1:
        raise ValueError("Unsupported Sniper crop manifest schema")
    folds = {}
    for fold in ("train", "val"):
        rows = preparation["crops"][fold]
        sources = {row["source"] for row in rows}
        scenes = _scene_set(sources)
        counts = preparation["counts"][fold]
        if (not sources or any(Path(row["source"]).name != row["source"]
                               or scene_id(row["source"]) != row["scene_id"] for row in rows)
                or len(rows) != counts["crops"] or len(sources) != counts["source_images"]
                or scenes != set(counts["scene_ids"])):
            raise ValueError(f"Sniper crop provenance disagrees with the {fold} fold summary")
        folds[fold] = sources
    return folds, dict(training_manifest_sha256=sha256(training_path),
                       prepare_manifest_sha256=training["prepare_manifest_sha256"])


def selection_cohort(settings):
    """Check frozen split metadata and actual crop sources before any model runs."""
    splits_path = DATA / "splits.json"
    metadata = read_json(splits_path)
    splits = metadata["splits"]
    names = {key: _split_members(splits, key) for key in
             ("development", "parameters", "train_remainder", "train_monitor", "official_val")}
    dev_path, param_path = DATA / "development.json", DATA / "parameters.json"
    development = _load_gt(dev_path, SPLIT_COUNTS["development"])
    parameters = _load_gt(param_path, SPLIT_COUNTS["parameters"])
    for key, data in (("development", development), ("parameters", parameters)):
        if image_names(data["images"]) != names[key]:
            raise ValueError(f"Stage 3 manifest disagrees with {key} COCO membership")
    pool_path = ROOT / "runs/stage4/data/train_pool.json"
    pool = image_names(read_json(pool_path)["images"])
    if pool != names["train_remainder"]:
        raise ValueError("Stage 4 train_pool disagrees with the frozen Stage 3 train_remainder")
    hashes = settings["weights_sha256"]
    folds, provenance = _sniper_provenance(ROOT / settings["weights"]["SniperNWD"],
                                          hashes["SniperNWD"], hashes["T0_640"])
    if not folds["train"] <= pool or not folds["val"] <= names["train_monitor"]:
        raise ValueError("Sniper train and validation crops must come from train_pool and train_monitor, respectively")

    scenes = {key: _scene_set(group) for key, group in names.items() if key != "train_remainder"}
    scenes.update(train_pool=_scene_set(pool), sniper_train=_scene_set(folds["train"]),
                  sniper_val=_scene_set(folds["val"]))
    assert_scene_disjoint(development=scenes["development"], parameters=scenes["parameters"])
    assert_scene_disjoint(train_pool=scenes["train_pool"], train_monitor=scenes["train_monitor"])
    assert_scene_disjoint(sniper_train=scenes["sniper_train"], sniper_val=scenes["sniper_val"])
    scenes["train_union"] = scenes["train_pool"] | scenes["sniper_train"] | scenes["sniper_val"]
    scenes["clean_100"] = scenes["development"] | scenes["parameters"]
    assert_scene_disjoint(**{key: scenes[key] for key in ("train_union", "clean_100", "official_val")})
    for key, count in SCENE_COUNTS.items():
        if len(scenes[key]) != count:
            raise ValueError(f"Expected {count} scenes for {key}, found {len(scenes[key])}")

    gt = merge_clean_100(development, parameters)
    image_names(gt["images"], SPLIT_COUNTS["clean_100"])
    audit = dict(scene_ids={key: sorted(values) for key, values in scenes.items()},
                 train_pool_sniper_train_overlap=sorted(scenes["train_pool"] & scenes["sniper_train"]),
                 source_image_counts={key: len(rows) for key, rows in
                                      dict(train_pool=pool, sniper_train=folds["train"], sniper_val=folds["val"],
                                           **{k: names[k] for k in SPLIT_COUNTS if k != "clean_100"}).items()},
                 source_id_collisions={key: len({row["id"] for row in development.get(key, ())}
                                                & {row["id"] for row in parameters.get(key, ())})
                                       for key in ("images", *ANNOTATION_KEYS)},
                 official_names_sha256=_names_digest(names["official_val"]),
                 official_image_root=metadata["sources"]["val"]["image_root"],
                 development_sha256=sha256(dev_path), parameters_sha256=sha256(param_path),
                 splits_sha256=sha256(splits_path), train_pool_sha256=sha256(pool_path), **provenance)
    return gt, audit


def interleaved_schedule(images, methods, repeats=TIMING_REPEATS):
    """Visit each pair once per repeat, reversing method positions for each image."""
    forward = tuple(methods)
    reverse = forward[::-1]
    for repeat in range(repeats):
        for index, image in enumerate(images):
            yield repeat, index, image, reverse if (repeat + index) % 2 else forward


@dataclass
class FrameCache:
    shape: tuple[int, int]
    baselines: dict
    scouts: dict
    windows: dict
    local: dict

    def boxes(self):
        for rows in (*self.baselines.values(), *self.scouts.values()):
            yield from rows
        for crops in self.local.values():
            for rows in crops:
                yield from rows

    def fuse(self, method, config):
        if method.sniper is None:
            return self.baselines[method.name]
        return fuse_ctcf(self.scouts[method.scout], self.local[method.name], self.windows[method.name],
                         self.shape, budget=4, config=config)


class FinalPipeline(Pipeline):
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
        with self.torch.inference_mode():
            raw = detector.raw(prepared)
            if profile is not None:
                self.sync()
            forward = perf_counter()
            p_obj = None
            if semantic:
                probs, geometry = extract_p3_probs(raw, prepared, nc=detector.nc)
            extracted = perf_counter()
            # Keep box conversion and class offsets in FP32 for both precisions.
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

    def frame(self, image, methods, profile=None, calls=None):
        from map_yolo.benchmark_windows import sahi_windows

        cfg = self.cfg
        shape = image.shape[:2]
        mode = "scout" if any(method.sniper for method in methods) else "baseline"
        scout_keys = {(method.scout, method.size) for method in methods
                      if method.selector in ("p3_cluster", "hybrid_cluster")}
        start = perf_counter()
        forwards = {}
        for method in methods:
            key = method.scout, method.size
            if key not in forwards:
                forwards[key] = self.infer_frame_input(image, *key, mode, profile, calls,
                                                       cap=cfg["predict"]["max_det"], semantic=key in scout_keys)
        cache = FrameCache(shape, {}, {}, {}, {})
        for method in methods:
            rows, _ = forwards[method.scout, method.size]
            if method.sniper is None:
                cache.baselines[method.name] = _rows(rows[:self.fusion.max_det])
            elif method.scout not in cache.scouts:
                cache.scouts[method.scout] = _rows(rows[:cfg["base_cap"]])
        residual, grid = None, None
        reliable, selected, canvases = {}, {}, {}

        for method in methods:
            if method.sniper is None:
                continue
            key = method.scout, method.selector
            if key not in selected:
                if method.selector in ("residual_peak", "hybrid_cluster") and residual is None:
                    response = cfg["residual"]
                    residual, stages = make_response(image, response["method"], response["size"],
                                                      cfg["blur_kernel"], cfg["top_k"])
                    if profile is not None:
                        profile.update({f"residual_{name}": value for name, value in stages.items()})
                if method.selector == "sahi_grid4":
                    grid, _ = sahi_windows(shape, side=cfg["crop_side"], overlap=cfg["sahi_overlap"],
                                           budget=cfg["budget"])
                    windows = grid
                else:
                    rows, p_obj = forwards[method.scout, method.size]
                    if method.scout not in reliable:
                        reliable[method.scout] = self._reliable(rows, shape, profile)
                    boxes, reference_side = reliable[method.scout]
                    windows = self._select(method, shape, rows, p_obj, boxes, reference_side, residual, profile)
                if len(windows) < cfg["budget"]:
                    begin = perf_counter()
                    if grid is None:
                        grid, _ = sahi_windows(shape, side=cfg["crop_side"], overlap=cfg["sahi_overlap"],
                                               budget=cfg["budget"])
                    windows = list(dict.fromkeys((*windows, *grid)))[:cfg["budget"]]
                    if profile is not None:
                        profile["select_ms"] += (perf_counter() - begin) * 1000
                selected[key] = tuple(windows)
            windows = cache.windows[method.name] = selected[key]
            canvas_key = windows, method.mode, method.sniper
            if canvas_key not in canvases:
                canvases[canvas_key] = self._crop_predictions(image, method, windows, profile, calls)
            cache.local[method.name] = canvases[canvas_key]
        if profile is not None:
            accounted = sum(value for name, value in profile.items() if name != "decode_ms")
            profile["frame_overhead_ms"] = max(0.0, (perf_counter() - start) * 1000 - accounted)
        return cache

    def _reliable(self, rows, shape, profile):
        start = perf_counter()
        sx, sy = effective_scales(shape[1], shape[0], self.fusion.reference_size)
        sizes = rows[:, 2:4] - rows[:, :2]
        area = sizes[:, 0] * sx * sizes[:, 1] * sy
        side = np.sqrt(area)
        reliable = (area >= self.cfg["mask_min_side"] ** 2) & (rows[:, 4] >= self.cfg["reliable_conf"])
        boxes = rows[reliable, :4]
        if profile is not None:
            profile["reliable_boxes_ms"] += (perf_counter() - start) * 1000
        return boxes, side

    def _select(self, method, shape, rows, p_obj, boxes, reference_side, residual, profile):
        cfg = self.cfg
        kwargs = dict(limit=cfg["budget"], side=cfg["crop_side"], suppress_iou=cfg["suppress_iou"],
                      cell=cfg["peak_cell"])
        start = perf_counter()
        if method.selector == "residual_peak":
            mask = draw_mask(shape, boxes, kind="shrink", shrink=cfg["shrink"]) if len(boxes) else None
            prior_done = perf_counter()
            windows, _ = select_windows(residual, shape, **kwargs, soft_mask=mask,
                                        mask_factor=1 - cfg["mask_suppress"])
        else:
            weight = cfg["t10_suspect_weight"] if method.scout == "T10" else 0.0
            suspects = [dict(xyxy=row[:4], confidence=float(row[4]), ref_side=float(side))
                        for row, side in zip(rows, reference_side)
                        if side < 24 and 0.02 <= row[4] < cfg["reliable_conf"]] if weight else ()
            alpha = cfg["hybrid_alpha"] if method.selector == "hybrid_cluster" else 0.0
            prior = build_prior(p_obj, reliable_boxes=boxes, image_shape=shape, shrink=cfg["shrink"],
                                residual=residual, alpha_res=alpha, gamma=cfg["gamma"],
                                mask_suppress=cfg["mask_suppress"], suspect_regions=suspects,
                                suspect_weight=weight, reliable_conf=cfg["reliable_conf"])
            prior_done = perf_counter()
            windows = select_cluster_windows(prior, shape, **kwargs, decay_factor=cfg["decay_factor"],
                                             grid_stride=cfg["grid_stride"])
        if profile is not None:
            profile["prior_ms"] += (prior_done - start) * 1000
            profile["select_ms"] += (perf_counter() - prior_done) * 1000
        return windows

    def _crop_predictions(self, image, method, windows, profile, calls):
        if not windows:
            return []
        cfg = self.cfg
        tile = TILES[method.mode]
        per_window = cfg["window_cap"]
        if tile is None:
            local = []
            for x1, y1, x2, y2 in windows:
                rows, _ = self.infer_frame_input(image[y1:y2, x1:x2], method.sniper, 640, "sniper",
                                                 profile, calls, cap=cfg["canvas_cap"])
                start = perf_counter()
                local.append(_rows(rows[:per_window], dx=x1, dy=y1))
                if profile is not None:
                    profile["unpack_ms"] += (perf_counter() - start) * 1000
            return local
        start = perf_counter()
        canvas, layout = pack_windows_canvas(image, windows, tile_px=tile, gutter_px=cfg["gutter_px"])
        if profile is not None:
            profile["pack_ms"] += (perf_counter() - start) * 1000
        packed, _ = self.infer_frame_input(canvas, method.sniper, max(canvas.shape[:2]), "sniper",
                                           profile, calls, cap=cfg["canvas_cap"])
        start = perf_counter()
        local = unpack_canvas_detections(packed, layout, gutter_tol_px=cfg["gutter_tol_px"])
        if profile is not None:
            profile["unpack_ms"] += (perf_counter() - start) * 1000
        return [rows[:per_window] for rows in local]


class FinalQuality(Quality):
    def __init__(self, gt, settings, fusion):
        super().__init__(gt, settings, fusion)
        self.ignore_regions = defaultdict(list)
        for row in gt["ignored_regions"]:
            self.ignore_regions[row["image_id"]].append(row)
        self.tiny_ids = {row["id"] for rows in self.tiny.values() for row in rows}

    def excluded_boxes(self, identity, frame):
        height, width = frame.shape
        integral = _ignore_integral(self.ignore_regions.get(identity), width, height)
        if integral is None:
            return frozenset()
        # CTCF emits the coordinates of one source detection for every box.
        # Reuse ignore-region decisions across every cached fusion trial.
        candidates = {tuple(row["xyxy"]) for row in frame.boxes()}
        return frozenset((x, y, x2, y2) for x, y, x2, y2 in candidates
                         if _in_ignore_region((x, y, x2 - x, y2 - y), integral))

    def grouped(self, identity, rows, excluded):
        grouped = defaultdict(list)
        for row in rows:
            box = tuple(row["xyxy"])
            if box not in excluded:
                category = self.class_map[row["class_id"]]
                grouped[identity, category].append((row["confidence"], box))
        return grouped

    def _point(self, grouped, ranges):
        # Grouping preserves the detector or fusion score order.
        working = {key: [row for row in rows if row[0] >= self.fusion.match_conf]
                   for key, rows in grouped.items() if rows and rows[0][0] >= self.fusion.match_conf}
        with redirect_stdout(StringIO()):
            return _evaluate(self.truth, working, self.scales, ranges, [self.fusion.match_iou],
                             self.fusion.max_det, ap=False)

    def tiny_hits(self, grouped=None, *, point=None):
        if point is None:
            point = self._point(grouped, [RANGES[0]])
        return self.tiny_ids & _object_matches(point, RANGES[0], self.fusion.match_iou).keys()

    def _ap(self, grouped, ranges):
        from evaluate_stage3_benchmark import _fast_ap

        with redirect_stdout(StringIO()):
            return _fast_ap(self.truth, grouped, self.scales, ranges, self.fusion.max_det)

    def summary(self, grouped, scout_hits=None):
        point = self._point(grouped, RANGES)
        ap = self._ap(grouped, RANGES)
        bands = self._point_by_band(point)
        for index, band in enumerate(BANDS):
            bands[band].update(_ap_stats(ap, index))
        hits = self.tiny_hits(point=point)
        result = dict(bands=bands, tiny_matched=len(hits))
        if scout_hits is not None:
            result.update(scout_tiny_matched=len(scout_hits), recovered=len(hits - scout_hits),
                          lost=len(scout_hits - hits))
        return result

    def calibration_score(self, grouped, scout_hits, regular_floor):
        lost = len(scout_hits - self.tiny_hits(grouped))
        ap = self._ap(grouped, [RANGES[1], RANGES[3]])
        tiny, regular = (_ap_stats(ap, index)["ap50_95"] for index in range(2))
        if tiny is None or regular is None:
            raise ValueError("Both tiny and regular AP must be defined on clean_100")
        return dict(tiny_ap50_95=tiny, regular_ap50_95=regular, lost=lost,
                    eligible=lost == 0 and regular >= regular_floor)

    def coverage(self, windows, scout_hits, fraction):
        from study_multires import coverage

        missed = {identity: [row for row in targets if row["id"] not in scout_hits]
                  for identity, targets in self.tiny.items()}
        count = sum(map(len, missed.values()))
        covered = sum(int(coverage(rows, windows[identity], fraction).sum())
                      for identity, rows in missed.items() if rows)
        return dict(scout_missed=count, covered=covered, rate=covered / count if count else None,
                    mean_windows=float(np.mean([len(boxes) for boxes in windows.values()])))

    def waterfall(self, windows, local, scout_hits, quality, settings):
        from audit_loss_waterfall import compute_waterfall_counts

        missed = {identity: [row for row in targets if row["id"] not in scout_hits]
                  for identity, targets in self.tiny.items()}
        counts = compute_waterfall_counts(missed, windows, local, budget=settings["budget"],
                                          coverage_fraction=settings["coverage_fraction"], ap_conf=AP_CONF,
                                          match_conf=self.fusion.match_conf, match_iou=self.fusion.match_iou,
                                          recovered_count=quality["recovered"])
        counts["s4_ctcf_recovered"] = counts.pop("s4_legacy_fused_recovered")
        return dict(total_tiny=len(self.tiny_ids), s1_scout_matched=len(scout_hits),
                    s4_ctcf_lost=quality["lost"], **counts)


def _frames(gt, pipeline, scorer):
    for index, image in enumerate(gt["images"], 1):
        path = image_path(gt, image)
        pixels = imread(path)
        if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
            raise ValueError(f"Cannot decode the expected image dimensions: {path}")
        cached = pipeline.frame(pixels, METHODS)
        identity = image["id"]
        if index % 25 == 0 or index == len(gt["images"]):
            print(f"Cached Scout and crop inference for {index}/{len(gt['images'])} images", flush=True)
        yield identity, cached, scorer.excluded_boxes(identity, cached)


def _grouped_fusion(frames, scorer, method, config):
    grouped = {}
    for identity, frame, excluded in frames:
        grouped.update(scorer.grouped(identity, frame.fuse(method, config), excluded))
    return grouped


def _config_grid(initial):
    for values in product(*CALIBRATION_GRID.values()):
        choices = dict(zip(CALIBRATION_GRID, values))
        config = replace(initial, tau_by_budget={4: choices["tau_4"]}, temperature=choices["temperature"],
                         regular_factor=choices["regular_factor"], eta=choices["eta"], taper_px=12,
                         ios_threshold=0.6, crop_ios_threshold=0.8)
        yield choices, config


def _calibration_rank(row):
    return (-row["tiny_ap50_95"], -row["regular_ap50_95"], row["method"],
            *(row[key] for key in CALIBRATION_GRID))


def _calibrate(frames, scorer, scout_hits, regular_floor):
    table, winners = [], {}
    grid = tuple(_config_grid(scorer.fusion))
    for sniper in ("T0_640", "SniperNWD"):
        best = None
        for method in (candidate for candidate in ROUTES if candidate.sniper == sniper):
            for choices, config in grid:
                groups = _grouped_fusion(frames, scorer, method, config)
                row = dict(sniper=sniper, method=method.name, **choices,
                           **scorer.calibration_score(groups, scout_hits[method.scout], regular_floor))
                table.append(row)
                if row["eligible"] and (best is None or _calibration_rank(row) < _calibration_rank(best)):
                    best = dict(row, fusion=asdict(config))
            print(f"Calibrated {method.name} ({len(grid)} configurations)", flush=True)
        if best is not None:
            winners[sniper] = best
    return table, winners


def _environment(pipeline):
    torch = pipeline.torch
    return dict(device=str(pipeline.device), gpu=torch.cuda.get_device_name(pipeline.device),
                torch=str(torch.__version__), cuda=torch.version.cuda, half=pipeline.cfg["half"])


def _write_table(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _quality_csv(path, methods):
    rows = []
    for name, result in methods.items():
        quality = result["quality"]
        method = {k: v for k, v in result["method"].items() if k != "name"}
        row = dict(method=name, **method, eligible=result.get("eligible"), tiny_matched=quality["tiny_matched"],
                   scout_tiny_matched=quality.get("scout_tiny_matched"), recovered=quality.get("recovered"),
                   lost=quality.get("lost"))
        for band, values in quality["bands"].items():
            row.update({f"{band}_{key}": value for key, value in values.items()})
        row.update({f"coverage_{key}": value for key, value in result.get("coverage", {}).items()})
        row.update(result.get("four_stage_waterfall", {}))
        if fusion := result.get("fusion"):
            row.update({key: fusion[key] for key in ("temperature", "eta", "regular_factor")},
                       tau_4=next(iter(fusion["tau_by_budget"].values())))
        rows.append(row)
    _write_table(path, rows)


def _settings(args):
    # Retain the established Stage 4 postprocessing and Step 1 residual settings.
    args.half, args.repeats, args.warmup = False, TIMING_REPEATS, 3
    settings = _selection_settings(args)
    sniper = (ROOT / (args.sniper_weights or DEFAULT_SNIPER)).resolve(strict=True)
    settings["weights"]["SniperNWD"] = sniper.as_posix()
    settings["weights_sha256"]["SniperNWD"] = sha256(sniper)
    settings["predict"].update(conf=AP_CONF, max_det=AP_SCOUT_CAP)
    settings.update(canvas_cap=AP_CANVAS_CAP, window_cap=AP_WINDOW_CAP, mask_min_side=24,
                    sahi_overlap=0.2, hybrid_alpha=0.25, t10_suspect_weight=0.5)
    return settings


def _verify_weights(settings):
    for model in ("T0_640", "T10", "SniperNWD"):
        if sha256(ROOT / settings["weights"][model]) != settings["weights_sha256"][model]:
            raise ValueError(f"Checkpoint changed since selection: {model}")


def selection(args):
    if FROZEN.exists():
        raise FileExistsError(f"A clean_100 freeze already exists at {FROZEN}")
    settings = _settings(args)
    gt, audit = selection_cohort(settings)
    pipeline = FinalPipeline(settings)
    scorer = FinalQuality(gt, settings, pipeline.fusion)
    frames = list(_frames(gt, pipeline, scorer))
    scout_groups = defaultdict(dict)
    for identity, frame, excluded in frames:
        for model, rows in frame.scouts.items():
            scout_groups[model].update(scorer.grouped(identity, rows, excluded))
    scout_hits = {model: scorer.tiny_hits(groups) for model, groups in scout_groups.items()}
    results = {}
    for method in BASELINES:
        quality = scorer.summary(_grouped_fusion(frames, scorer, method, None))
        results[method.name] = dict(method=asdict(method), quality=quality, fusion=None)
    baseline = results[BASELINES[0].name]["quality"]["bands"]["regular"]["ap50_95"]
    if baseline is None:
        raise ValueError("B0 regular AP must be defined on clean_100")
    floor = baseline - MAX_REGULAR_DROP
    calibration, winners = _calibrate(frames, scorer, scout_hits, floor)
    overall = min(winners.values(), key=_calibration_rank)["method"] if winners else None
    for method in (GRID, *ROUTES):
        winner = winners.get(method.sniper)
        if winner is None:
            # Publish the best measured ablation for diagnosis, with no replay lock.
            family = [row for row in calibration if row["sniper"] == method.sniper]
            candidate = min(family, key=lambda row: (row["lost"], *_calibration_rank(row)))
            config = next(value for choices, value in _config_grid(pipeline.fusion)
                          if all(candidate[key] == choice for key, choice in choices.items()))
        else:
            config = _fusion_config(winner["fusion"])
        hits = scout_hits[method.scout]
        quality = scorer.summary(_grouped_fusion(frames, scorer, method, config), hits)
        coverage = scorer.coverage({identity: frame.windows[method.name] for identity, frame, _ in frames},
                                   hits, settings["coverage_fraction"])
        eligible = quality["lost"] == 0 and quality["bands"]["regular"]["ap50_95"] >= floor
        results[method.name] = dict(method=asdict(method), quality=quality, coverage=coverage,
                                    eligible=eligible, fusion=asdict(config))
    protocol = dict(grid=CALIBRATION_GRID, regular_ap_floor=floor, max_regular_ap_drop=MAX_REGULAR_DROP,
                    max_tiny_ids_lost=0, selection_scope="best eligible Route B ladder method and config per Sniper",
                    tie_breaks=["higher tiny AP50:95", "higher regular AP50:95", "method name", "grid values"],
                    baseline=BASELINES[0].name, tiny_lost_reference="each method's Scout at match_conf")
    report = dict(split="clean_100", images=SPLIT_COUNTS["clean_100"], scenes=SCENE_COUNTS["clean_100"],
                  cohort=audit, settings=settings, protocol=protocol, environment=_environment(pipeline),
                  selected_by_sniper=winners, selected_route=overall, methods=results, calibration=calibration)
    _write_json(SELECTION, report)
    _quality_csv(SELECTION.with_suffix(".csv"), results)
    _write_table(OUT / "clean_100_calibration.csv", calibration)
    if set(winners) != {"T0_640", "SniperNWD"}:
        raise RuntimeError(f"No eligible clean_100 calibration for {sorted({'T0_640', 'SniperNWD'} - winners.keys())}. "
                           f"See {SELECTION}")
    _verify_weights(settings)
    locked = [{"method": asdict(method), "fusion": results[method.name]["fusion"]} for method in METHODS]
    _write_json(FROZEN, dict(schema_version=1, selection_split="clean_100", selection_images=100,
                             selection_sha256=sha256(SELECTION), selected_route=overall, settings=settings,
                             selected_by_sniper=winners, methods=locked))
    print(f"Froze clean_100 selection in {FROZEN}", flush=True)


def _validate_freeze():
    if not FROZEN.is_file():
        raise FileNotFoundError(f"Run --stage selection to create {FROZEN}")
    digest = sha256(FROZEN)
    lock = read_json(FROZEN)
    signature = lock["schema_version"], lock["selection_split"], lock["selection_images"]
    if signature != (1, "clean_100", SPLIT_COUNTS["clean_100"]) or sha256(SELECTION) != lock["selection_sha256"]:
        raise ValueError("The freeze does not match the clean_100 selection report")
    report = read_json(SELECTION)
    if ((report["split"], report["images"], report["scenes"]) != ("clean_100", 100, 26)
            or any(lock[key] != report[key] for key in ("settings", "selected_route", "selected_by_sniper"))
            or [item["method"] for item in lock["methods"]] != [asdict(method) for method in METHODS]):
        raise ValueError("Frozen methods or settings differ from the clean_100 protocol")
    cohort = report["cohort"]
    scenes = {key: set(values) for key, values in cohort["scene_ids"].items()}
    assert_scene_disjoint(development=scenes["development"], parameters=scenes["parameters"])
    assert_scene_disjoint(**{key: scenes[key] for key in ("train_union", "clean_100", "official_val")})
    if (scenes["clean_100"] != scenes["development"] | scenes["parameters"]
            or scenes["train_union"] != scenes["train_pool"] | scenes["sniper_train"] | scenes["sniper_val"]
            or not scenes["sniper_train"] <= scenes["train_pool"] or not scenes["sniper_val"] <= scenes["train_monitor"]
            or any(len(scenes[key]) != count for key, count in SCENE_COUNTS.items())):
        raise ValueError("Frozen scene audit disagrees with the training provenance or held-out cohort sizes")

    selected = lock["selected_by_sniper"]
    if set(selected) != {"T0_640", "SniperNWD"}:
        raise ValueError("Both Sniper models require an eligible clean_100 calibration")
    initial = _fusion_config(lock["settings"]["fusion"])
    grid = tuple(_config_grid(initial))
    reference = report["methods"][BASELINES[0].name]["quality"]["bands"]["regular"]["ap50_95"]
    regular_floor = reference - MAX_REGULAR_DROP
    expected_trials = {(method.sniper, method.name, *choices.values()) for method in ROUTES for choices, _ in grid}
    calibration = report["calibration"]
    observed_trials = {(row["sniper"], row["method"], *(row[k] for k in CALIBRATION_GRID)) for row in calibration}
    if (report["protocol"]["regular_ap_floor"] != regular_floor or len(calibration) != len(expected_trials)
            or observed_trials != expected_trials
            or any(row["eligible"] != (row["lost"] == 0 and row["regular_ap50_95"] >= regular_floor)
                   for row in calibration)):
        raise ValueError("Frozen calibration does not cover the full clean_100 grid and eligibility rule")
    for sniper, winner in selected.items():
        candidates = [row for row in calibration if row["sniper"] == sniper and row["eligible"]]
        expected = min(candidates, key=_calibration_rank, default=None)
        trial = report["methods"][winner["method"]]
        if (expected is None or {key: winner[key] for key in expected} != expected
                or not trial["eligible"] or trial["method"]["sniper"] != sniper
                or not any(all(winner[key] == value for key, value in choices.items())
                           and _fusion_config(winner["fusion"]) == config for choices, config in grid)):
            raise ValueError(f"Invalid eligible calibration for {sniper}")
    if lock["selected_route"] != min(selected.values(), key=_calibration_rank)["method"]:
        raise ValueError("Overall winner disagrees with eligible Sniper calibrations")
    configs = {}
    for method, item in zip(METHODS, lock["methods"]):
        expected = selected[method.sniper]["fusion"] if method.sniper else None
        if item["fusion"] != expected or item != {key: report["methods"][method.name][key] for key in item}:
            raise ValueError(f"Frozen method disagrees with its calibration: {method.name}")
        configs[method.name] = _fusion_config(expected) if expected is not None else None
    _verify_weights(lock["settings"])
    return lock, digest, configs, cohort


def _check_freeze_unchanged(lock, digest):
    if sha256(FROZEN) != digest or sha256(SELECTION) != lock["selection_sha256"]:
        raise ValueError("Clean-100 freeze changed during the benchmark")
    _verify_weights(lock["settings"])


def official_val():
    lock, digest, configs, cohort = _validate_freeze()
    if OFFICIAL.is_file():
        recorded = read_json(OFFICIAL)
        if recorded["frozen_sha256"] != digest:
            raise ValueError("Existing official results belong to another freeze")
        if not OFFICIAL.with_suffix(".csv").is_file():
            _quality_csv(OFFICIAL.with_suffix(".csv"), recorded["methods"])
        print(f"Official confirmation already recorded in {OFFICIAL}", flush=True)
        return
    path = DATA / "official_val.json"
    gt = _load_gt(path, SPLIT_COUNTS["official_val"])
    names = image_names(gt["images"])
    if (_names_digest(names) != cohort["official_names_sha256"]
            or _scene_set(names) != set(cohort["scene_ids"]["official_val"])):
        raise ValueError("Official COCO image membership disagrees with the frozen scene audit")

    settings = lock["settings"]
    pipeline = FinalPipeline(settings)
    scorer = FinalQuality(gt, settings, pipeline.fusion)
    grouped, scouts, windows, local = (defaultdict(dict) for _ in range(4))
    for identity, frame, excluded in _frames(gt, pipeline, scorer):
        for method in METHODS:
            packed = frame.fuse(method, configs[method.name])
            grouped[method.name].update(scorer.grouped(identity, packed, excluded))
            if method.sniper:
                windows[method.name][identity] = frame.windows[method.name]
            if method in WATERFALL_METHODS:
                local[method.name][identity] = [
                    [row for row in rows if tuple(row["xyxy"]) not in excluded]
                    for rows in frame.local[method.name]]
        for model, rows in frame.scouts.items():
            scouts[model].update(scorer.grouped(identity, rows, excluded))

    hits = {model: scorer.tiny_hits(groups) for model, groups in scouts.items()}
    methods = {}
    for method in METHODS:
        prior = hits[method.scout] if method.sniper else None
        quality = scorer.summary(grouped.pop(method.name), prior)
        config = configs[method.name]
        result = dict(method=asdict(method), quality=quality, fusion=asdict(config) if config else None)
        if prior is not None:
            result["coverage"] = scorer.coverage(windows[method.name], prior, settings["coverage_fraction"])
        if method in WATERFALL_METHODS:
            result["four_stage_waterfall"] = scorer.waterfall(windows[method.name], local.pop(method.name),
                                                              prior, quality, settings)
        methods[method.name] = result
        print(f"Scored {method.name} on official_val", flush=True)
    _check_freeze_unchanged(lock, digest)
    _write_json(OFFICIAL, dict(split="official_val", images=548, scenes=76, frozen_sha256=digest,
                               annotations_sha256=sha256(path), selected_route=lock["selected_route"],
                               environment=_environment(pipeline),
                               waterfall_crop_work_conf=pipeline.fusion.match_conf, methods=methods))
    _quality_csv(OFFICIAL.with_suffix(".csv"), methods)


def timing_files(root, cohort):
    files = sorted(path for path in root.glob("*.jpg") if path.is_file())
    names = {path.name for path in files}
    if (len(names) != SPLIT_COUNTS["official_val"] or _names_digest(names) != cohort["official_names_sha256"]
            or _scene_set(names) != set(cohort["scene_ids"]["official_val"])):
        raise ValueError(f"Image directory does not match the frozen 548 official_val filenames: {root}")
    return random.Random(TIMING_SEED).sample(files, TIMING_IMAGES)


def _time_precision(settings, configs, files, half):
    predict = dict(settings["predict"], conf=TIMING_CONF, max_det=TIMING_CAP)
    pipeline = FinalPipeline(dict(settings, half=half, predict=predict, base_cap=TIMING_CAP,
                                  canvas_cap=TIMING_CAP))
    pipeline.fusion = replace(pipeline.fusion, max_det=TIMING_CAP)
    configs = {method.name: (replace(configs[method.name], max_det=TIMING_CAP) if method.sniper else None)
               for method in TIMED_METHODS}
    for path in files[:settings["warmup"]]:
        pixels = imread(path)
        if pixels is None:
            raise OSError(f"Cannot decode {path}")
        for method in TIMED_METHODS:
            pipeline.frame(pixels, (method,)).fuse(method, configs[method.name])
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
            parts, calls = defaultdict(float, decode_ms=(decoded - start) * 1000), []
            frame = pipeline.frame(pixels, (method,), parts, calls)
            fused_start = perf_counter()
            results = frame.fuse(method, configs[method.name])
            if method.sniper:
                results = [row for row in results if row["confidence"] >= TIMING_CONF]
                parts["fusion_ms"] = (perf_counter() - fused_start) * 1000
            pipeline.sync()
            elapsed = (perf_counter() - start) * 1000
            peak = cuda.max_memory_allocated(pipeline.device)
            samples[method.name].append(dict(image=path.name, repeat=repeat, image_index=image_index,
                                             position=position, order="reverse" if (repeat + image_index) % 2 else "forward",
                                             e2e_ms=elapsed, stages=dict(parts), detections=len(results),
                                             peak_allocated_mib=peak / 2**20,
                                             peak_increment_mib=(peak - allocated) / 2**20))
            traces[method.name].append(Counter(calls))
    del frame, results, pixels
    results = {}
    for method in TIMED_METHODS:
        trials = samples[method.name]
        summary = pipeline.summarize([dict(row["stages"], e2e_ms=row["e2e_ms"]) for row in trials],
                                     traces[method.name])
        for key in ("peak_allocated_mib", "peak_increment_mib"):
            summary[key] = max(row[key] for row in trials)
        results[method.name] = dict(method=asdict(method), **summary, trials=trials)
    environment = _environment(pipeline)
    del pipeline
    cuda.empty_cache()
    return dict(environment=environment, methods=results)


def _timing_csv(report):
    rows = []
    for precision, result in report["precisions"].items():
        for method, values in result["methods"].items():
            keys = ("median_ms", "p90_ms", "peak_allocated_mib", "peak_increment_mib", "gflops", "samples",
                    "meets_realtime_budget")
            row = dict(precision=precision, method=method, **{key: values[key] for key in keys})
            row.update({key.removesuffix("_ms") + "_median_ms": stats["median"]
                        for key, stats in values["stage_ms"].items()})
            rows.append(row)
    _write_table(TIMING.with_suffix(".csv"), rows)


def timing(image_root):
    lock, digest, configs, cohort = _validate_freeze()
    root = image_root or Path(cohort["official_image_root"])
    files = timing_files(root, cohort)
    configs[SEQUENTIAL.name] = configs[ROUTES[5].name]
    precisions = {}
    for half in (False, True):
        key = "FP16" if half else "FP32"
        print(f"Timing {key} on {len(files)} paired images", flush=True)
        precisions[key] = _time_precision(lock["settings"], configs, files, half)
    _check_freeze_unchanged(lock, digest)
    report = dict(split="official_val_images", frozen_sha256=digest, seed=TIMING_SEED,
                  images=[path.name for path in files], repeats=TIMING_REPEATS, conf=TIMING_CONF,
                  max_det=TIMING_CAP, window_max_det=AP_WINDOW_CAP, e2e_includes_decode=True,
                  peak_memory_includes_resident_weights=True, precisions=precisions)
    _write_json(TIMING, report)
    _timing_csv(report)


@contextmanager
def _stage_lock():
    marker = OUT / "benchmark.lock"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        marker.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("selection", "official_val", "timing"), required=True)
    parser.add_argument("--device", help="Selection CUDA device, frozen for replay")
    parser.add_argument("--sniper-weights", type=Path, help="Selection checkpoint. Defaults to SniperNWD last.pt")
    parser.add_argument("--official-image-root", type=Path, help="Timing image directory if the dataset moved")
    args = parser.parse_args()
    if args.stage != "selection" and (args.device is not None or args.sniper_weights is not None):
        parser.error("Checkpoint and device overrides are selection-only")
    if args.stage != "timing" and args.official_image_root is not None:
        parser.error("--official-image-root is timing-only")
    OUT.mkdir(parents=True, exist_ok=True)
    runtime = OUT / "runtime"
    runtime.mkdir(exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(runtime)
    os.environ["MPLCONFIGDIR"] = str(runtime)
    with _stage_lock():
        if args.stage == "selection":
            selection(args)
        elif args.stage == "official_val":
            official_val()
        else:
            timing(args.official_image_root)


if __name__ == "__main__":
    main()
