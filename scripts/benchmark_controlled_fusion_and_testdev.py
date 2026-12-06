"""Run the controlled official-val factorial and the frozen test-dev confirmation."""

from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from stage4_common import DATA, ROOT, image_path, imread, read_json, sha256
from benchmark_external_baselines import (
    ForwardCall, full_sahi_grid, fuse_sahi_nms, fuse_sahi_wbf, load_official_gt,
)
from benchmark_route_b_cudagraph import CUDAGraphPipeline
from run_route_b_final_benchmark import (
    BASELINES, OUT, ROUTES, TIMING_CAP, TIMING_CONF, TIMING_IMAGES, TIMING_REPEATS, TIMING_SEED,
    FinalQuality, FrameCache, Method, _check_freeze_unchanged, _environment, _load_gt, _rows,
    _scene_set, _split_members, _validate_freeze, _write_json, _write_table, image_names,
    interleaved_schedule,
)
from study_route_b_priors_and_packing import BANDS, RANGES, TILES

import torch
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import scale_boxes

from map_yolo.benchmark_windows import sahi_windows
from map_yolo.canvas_packing import CanvasSlot, pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.scale_metrics import COCO_IOUS, _ap_stats, _evaluate
from map_yolo.scahi_fusion import (
    PRESET_VISDRONE_F5, PRESET_YOLO26_REFINED_F13, Detection, Window,
    dense_from_packed_canvas, dense_from_tile, dense_from_whole, fuse_scahi,
)
from map_yolo.semantic_prior import extract_p3_probs, p3_heatmaps

if TYPE_CHECKING:
    from pycocotools.cocoeval import COCOeval


DEFAULT_T0_1280 = Path("runs/route_b/baselines/T0_1280/weights/last.pt")
TESTDEV_GT = ROOT / "data/visdrone/official_test_dev.json"
CONTROLLED_VAL = OUT / "controlled_fusion_val.json"
TESTDEV_SUMMARY = OUT / "frozen_testdev_summary.json"
TESTDEV_TIMING = OUT / "frozen_testdev_timing.json"
TINY_BUDGETS = (5.0, 8.0, 10.0, 15.0)
ALL_BUDGETS = (10.0, 15.0, 20.0)
OVERLAP = 0.2
GRID_SIDE = 640
MATCH_CONF = 0.25
MAX_DET = 500
REF = Method("B2_T0_1280@1280", scout="T0_1280", size=1280)
STRONG_640 = Method("B1_T0_1280@640", scout="T0_1280", size=640)
PRESETS = {"SCAHI_f5": PRESET_VISDRONE_F5, "SCAHI_f13": PRESET_YOLO26_REFINED_F13}
FUSIONS = ("NMS", "WBF", "SCAHI_f5", "SCAHI_f13", "CTCF")
TEST_FUSIONS = ("NMS", "WBF", "SCAHI_f13", "CTCF")
MIN_TAU_SPLAT = min(p.tau_splat for p in PRESETS.values())
type Grouped = dict[tuple[int, int], list[tuple[float, tuple[float, ...]]]]
type Dense = tuple[torch.Tensor, torch.Tensor]
type TileDense = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
type Metric = int | float | None


@dataclass(frozen=True)
class FusionGroup:
    prefix: str
    route: Method
    variants: tuple[str, ...]

    def name(self, fusion: str) -> str:
        return f"{self.prefix}_{fusion}"


G1 = FusionGroup("G1_T0_p3_pack960", ROUTES[3], FUSIONS)
G2 = FusionGroup("G2_Sniper_p3_pack960", ROUTES[7], FUSIONS)
G3 = FusionGroup("G3_T0_sahi640", replace(ROUTES[3], selector="SAHI_full_640", mode="full_grid_640"), FUSIONS)
G4 = FusionGroup("G4_Sniper_sahi640", replace(ROUTES[7], selector="SAHI_full_640", mode="full_grid_640"), FUSIONS)
VAL_GROUPS = (G1, G2, G3, G4)
RB3 = FusionGroup("RB7_T0_pack672", ROUTES[2], ("CTCF",))
RB7 = FusionGroup("RB7_Sniper_pack672", ROUTES[6], ("CTCF",))
RB10 = FusionGroup("RB10_T10_pack960_Sniper", ROUTES[9], ("CTCF",))
TEST_GROUPS = (
    RB3, RB7, replace(G1, variants=TEST_FUSIONS), replace(G2, variants=TEST_FUSIONS), RB10,
    replace(G3, variants=TEST_FUSIONS), replace(G4, variants=("NMS", "SCAHI_f13", "CTCF")),
)
TIME_GROUPS = (RB7, replace(G2, variants=("CTCF", "SCAHI_f13")), replace(G3, variants=("NMS", "SCAHI_f13")))
TEST_BASELINES = (*BASELINES, REF)
VAL_BASELINES = (*TEST_BASELINES, STRONG_640)


def iso_fp_tiny_recall(
    evaluated: COCOeval, *, ref_tiny_fp: float, ref_all_fp: float,
    tiny_budgets: Sequence[float] = TINY_BUDGETS, all_budgets: Sequence[float] = ALL_BUDGETS,
) -> dict[str, Metric]:
    """Sweep whole score ties over already matched all-area and tiny-area detections.

    COCO's stable greedy matching is independent per image, class, area and
    IoU. After removing a suffix, a retained detection sees the same earlier
    matches and the same ground truth (including ignored/crowd targets).
    """
    n_images = len(evaluated.params.imgIds)
    if n_images <= 0 or len(evaluated.params.iouThrs) != 1:
        raise ValueError("Iso-FP requires at least one image and one working-point IoU")
    all_entries, tiny_entries = [], []
    for item in evaluated.evalImgs:
        if item is not None:
            if item["aRng"] == RANGES[0]:
                all_entries.append(item)
            elif item["aRng"] == RANGES[1]:
                tiny_entries.append(item)
    tiny_gt = sum(np.count_nonzero(~entry["gtIgnore"].astype(bool)) for entry in tiny_entries)
    scores, tiny_tp, tiny_fp, all_fp = [], [], [], []
    # COCO emits the same image/class order within each area. Its stable score
    # sort also yields the same detection IDs across all area evaluations.
    for overall, tiny in zip(all_entries, tiny_entries, strict=True):
        if overall["dtIds"] != tiny["dtIds"]:
            raise ValueError("COCO area evaluations disagree on the ordered predictions")
        t_keep, a_keep = ~tiny["dtIgnore"][0], ~overall["dtIgnore"][0]
        t_match, a_match = tiny["dtMatches"][0] > 0, overall["dtMatches"][0] > 0
        kept = t_keep | a_keep
        scores.append(np.asarray(overall["dtScores"], dtype=np.float64)[kept])
        tiny_tp.append((t_keep & t_match)[kept])
        tiny_fp.append((t_keep & ~t_match)[kept])
        all_fp.append((a_keep & ~a_match)[kept])

    confidence = np.concatenate(scores) if scores else np.empty(0)
    order = np.argsort(-confidence, kind="stable")
    ranked = confidence[order]
    # A confidence threshold cannot divide a tie, including ties across images.
    ends = np.flatnonzero(np.r_[ranked[:-1] != ranked[1:], True]) if len(ranked) else np.empty(0, dtype=int)

    def cumulative(flags: list[NDArray[np.bool_]]) -> NDArray[np.int64]:
        if not flags:
            return np.zeros(1, dtype=np.int64)
        return np.r_[0, np.cumsum(np.concatenate(flags)[order], dtype=np.int64)[ends]]

    hits = cumulative(tiny_tp)
    result: dict[str, Metric] = {}
    for kind, flags, fixed, ref in (
        ("tiny", tiny_fp, tiny_budgets, ref_tiny_fp), ("all", all_fp, all_budgets, ref_all_fp),
    ):
        per_image = cumulative(flags) / n_images
        for label, budget in [*((str(float(b)), b) for b in fixed), ("ref", ref)]:
            if not np.isfinite(budget) or budget < 0:
                raise ValueError("FP/image budgets must be finite and nonnegative")
            prefix = int(np.searchsorted(per_image, budget, side="right") - 1)
            suffix = f"{kind}_fp_{label}"
            result[f"tiny_recall_at_{suffix}"] = int(hits[prefix]) / tiny_gt if tiny_gt else None
            result[f"threshold_at_{suffix}"] = float(ranked[ends[prefix - 1]]) if prefix else None
            result[f"achieved_fp_per_image_at_{suffix}"] = float(per_image[prefix])
    return result


@dataclass
class Forward:
    rows: NDArray[np.float32] | None
    p_obj: Any = None
    dense: Dense | TileDense | None = None


@dataclass
class TimingTrace:
    calls: list[ForwardCall]
    events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None


class ControlledPipeline(CUDAGraphPipeline):
    """One forward per pass. Materialize each view before a graph buffer can be reused."""

    def __init__(self, settings: dict[str, Any], *, graphs: bool = False) -> None:
        super().__init__(settings)
        self.graphs = graphs

    def forward(
        self, pixels: NDArray[np.uint8], model: str, size: int, role: str, *, cap: int,
        decoded: bool, dense: bool, semantic: bool = False, layout: Sequence[CanvasSlot] | None = None,
        tile: tuple[Window, int] | None = None, trace: TimingTrace | None = None,
    ) -> Forward:
        detector = self.detector(model, size)
        prepared = detector.prepare(pixels)
        with torch.no_grad():
            events = trace.events if trace is not None else None
            if events is not None:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record(torch.cuda.current_stream(self.device))
            raw = (self.graph_cache.run(detector.model, prepared.tensor, clone_output=False)
                   if self.graphs else detector.raw(prepared))
            if events is not None:
                end.record(torch.cuda.current_stream(self.device))
                events.append((start, end))
            if trace is not None:
                trace.calls.append((role, model, size, prepared.input_shape))
            p_obj = None
            if semantic:
                probs, geometry = extract_p3_probs(raw, prepared, nc=detector.nc)
                p_obj, _ = p3_heatmaps(probs, geometry)
            anchors = None
            if dense:
                kwargs = dict(nc=detector.nc, tau_splat=MIN_TAU_SPLAT)
                if layout is not None:
                    anchors = dense_from_packed_canvas(raw, prepared, layout,
                                                       gutter_tol_px=self.cfg["gutter_tol_px"], **kwargs)
                elif tile is not None:
                    anchors = dense_from_tile(raw, prepared, *tile, **kwargs)
                else:
                    anchors = dense_from_whole(raw, prepared, **kwargs)
            rows = None
            if decoded:
                predict = self.cfg["predict"]
                det = non_max_suppression(raw.float(), predict["conf"], predict["iou"], max_det=cap,
                                          nc=detector.nc, max_time_img=1e3)[0].clone()
                det[:, :4] = scale_boxes(prepared.input_shape, det[:, :4], prepared.shape)
                rows = det[:, :6].cpu().numpy()
                rows = rows[(rows[:, 2:4] > rows[:, :2]).all(axis=1)]
        return Forward(rows, p_obj, anchors)

    def _p3_windows(
        self, route: Method, shape: tuple[int, int], scout: Forward,
    ) -> tuple[Window, ...]:
        cfg = self.cfg
        if scout.rows is None:
            raise ValueError("P3 window selection requires the decoded Scout rows")
        reliable, ref_side = self._reliable(scout.rows, shape, None)
        windows = self._select(route, shape, scout.rows, scout.p_obj, reliable, ref_side, None, None)
        if len(windows) < cfg["budget"]:
            fallback, _ = sahi_windows(shape, side=cfg["crop_side"], overlap=cfg["sahi_overlap"],
                                       budget=cfg["budget"])
            windows = list(dict.fromkeys((*windows, *fallback)))[:cfg["budget"]]
        return tuple(windows)

    def _locals(
        self, pixels: NDArray[np.uint8], route: Method, windows: tuple[Window, ...], *,
        decoded: bool, dense: bool, trace: TimingTrace | None,
    ) -> tuple[list[list[Detection]], TileDense | None]:
        cfg = self.cfg
        if route.sniper is None:
            raise ValueError("Each fusion group requires a Sniper checkpoint")
        if not windows:
            return [], None
        if route.mode == "full_grid_640":
            local, tiles = [], []
            for index, (x1, y1, x2, y2) in enumerate(windows):
                crop = self.forward(pixels[y1:y2, x1:x2], route.sniper, GRID_SIDE, "sniper",
                                    cap=cfg["window_cap"], decoded=decoded, dense=dense,
                                    tile=(windows[index], index), trace=trace)
                if crop.rows is not None:
                    local.append(_rows(crop.rows, dx=x1, dy=y1))
                if crop.dense is not None:
                    tiles.append(crop.dense)
            if tiles:
                boxes, probs, ids = zip(*tiles, strict=True)
                return local, (torch.cat(boxes), torch.cat(probs), torch.cat(ids))
            return local, None

        tile_px = TILES[route.mode]
        canvas, layout = pack_windows_canvas(pixels, windows, tile_px=tile_px, gutter_px=cfg["gutter_px"])
        crop = self.forward(canvas, route.sniper, max(canvas.shape[:2]), "sniper", cap=cfg["canvas_cap"],
                            decoded=decoded, dense=dense, layout=layout, trace=trace)
        local = [] if crop.rows is None else unpack_canvas_detections(
            crop.rows, layout, gutter_tol_px=cfg["gutter_tol_px"])
        return [rows[:cfg["window_cap"]] for rows in local], crop.dense

    def predict_frame(
        self, pixels: NDArray[np.uint8], baselines: Sequence[Method], groups: Sequence[FusionGroup],
        configs: dict[str, FusionConfig], trace: TimingTrace | None = None, *,
        refine_configs: dict[str, FusionConfig] | None = None,
        route_windows: dict[str, tuple[Window, ...]] | None = None,
    ) -> tuple[dict[str, list[Detection]], dict[str, int]]:
        shape = pixels.shape[:2]
        p3_keys = {(g.route.scout, g.route.size) for g in groups if g.route.selector == "p3_cluster"}
        decoded_keys = {(method.scout, method.size) for method in baselines} | p3_keys
        dense_keys = set()
        for group in groups:
            key = group.route.scout, group.route.size
            if any(variant in PRESETS for variant in group.variants):
                dense_keys.add(key)
            if any(variant not in PRESETS for variant in group.variants):
                decoded_keys.add(key)

        keys = dict.fromkeys((method.scout, method.size)
                             for method in (*baselines, *(group.route for group in groups)))
        forwards = {key: self.forward(pixels, *key, "scout" if groups else "baseline",
                                      cap=self.cfg["predict"]["max_det"], decoded=key in decoded_keys,
                                      dense=key in dense_keys, semantic=key in p3_keys, trace=trace)
                    for key in keys}
        outputs = {method.name: _rows(forwards[method.scout, method.size].rows[:self.fusion.max_det])
                   for method in baselines}
        counts = dict.fromkeys(outputs, 0)
        decoded_scouts = {key: _rows(view.rows[:self.cfg["base_cap"]])
                          for key, view in forwards.items() if view.rows is not None and groups}
        selected: dict[tuple[str, int, str | None], tuple[Window, ...]] = {}
        for group in groups:
            route = group.route
            scout_key = route.scout, route.size
            selector_key = (*scout_key, route.selector) if route.mode != "full_grid_640" else ("grid", GRID_SIDE, None)
            if selector_key not in selected:
                if route.mode == "full_grid_640":
                    selected[selector_key] = tuple(full_sahi_grid(shape, GRID_SIDE, OVERLAP))
                elif route.selector == "sahi_grid4":
                    windows, _ = sahi_windows(shape, side=self.cfg["crop_side"],
                                              overlap=self.cfg["sahi_overlap"], budget=self.cfg["budget"])
                    selected[selector_key] = tuple(windows)
                else:
                    selected[selector_key] = self._p3_windows(route, shape, forwards[scout_key])
            windows = selected[selector_key]
            if route_windows is not None:
                route_windows[route.name] = windows
            local, anchors = self._locals(pixels, route, windows,
                                          decoded=any(v not in PRESETS for v in group.variants),
                                          dense=any(v in PRESETS for v in group.variants), trace=trace)
            base = decoded_scouts.get(scout_key, [])
            for variant in group.variants:
                name = group.name(variant)
                refine = refine_configs.get(name) if refine_configs is not None else None
                if variant == "CTCF" or refine is not None:
                    config = configs[route.name] if refine is None else refine
                    budget = self.cfg["budget"]
                    if route.mode == "full_grid_640":
                        budget = len(windows)
                        if config.tau_by_budget is not None:
                            config = replace(config, tau_by_budget={budget: config.tau_by_budget[self.cfg["budget"]]})
                    result = fuse_ctcf(base, local, windows, shape, budget=budget, config=config)
                elif variant == "NMS":
                    result = fuse_sahi_nms(base, local, max_det=self.fusion.max_det)
                elif variant == "WBF":
                    result = fuse_sahi_wbf(base, local, windows=windows, max_det=self.fusion.max_det)
                else:
                    params = replace(PRESETS[variant], top_k=self.fusion.max_det)
                    tiled = anchors if anchors is not None else ([], [], [])
                    result = fuse_scahi(*forwards[scout_key].dense, *tiled, windows, shape,
                                        params, overlap=OVERLAP, device=self.device)
                outputs[name], counts[name] = result, len(windows)
        return outputs, counts


def _baseline_provenance(path: Path, settings: dict[str, Any]) -> dict[str, str]:
    manifest_path = path.parent.parent / "training_manifest.json"
    manifest = read_json(manifest_path)
    stage4 = read_json(ROOT / "runs/stage4/training/T0_640/stage4_training.json")
    initializer = settings["weights_sha256"]["T0_640"]
    dataset = ROOT / "runs/stage4/data/yolo/dataset.yaml"
    checkpoint_sha = sha256(path)
    if (manifest["schema_version"] != 1 or manifest["ultralytics_args"]["imgsz"] != 1280
            or manifest["init_sha256"] != initializer or stage4["checkpoint_sha256"] != initializer
            or manifest["data_sha256"] != stage4["data_sha256"] or sha256(dataset) != stage4["data_sha256"]
            or manifest["checkpoint_sha256"] != checkpoint_sha):
        raise ValueError("T0_1280 must use the frozen T0_640 initializer, Stage 4 train_pool and 1280px training")
    return dict(init_sha256=initializer, data_sha256=stage4["data_sha256"],
                checkpoint_sha256=checkpoint_sha, manifest_sha256=sha256(manifest_path))


def _independent_testdev(gt: dict[str, Any], cohort: dict[str, Any]) -> dict[str, Any]:
    names = image_names(gt["images"], 1610)
    scenes = _scene_set(names)
    if len({row["id"] for row in gt["images"]}) != 1610 or len(scenes) != 61:
        raise ValueError("Test-dev must contain 1,610 distinct image IDs and 61 seven-digit scenes")
    manifest = DATA / "splits.json"
    if sha256(manifest) != cohort["splits_sha256"]:
        raise ValueError("The Stage 3 split manifest differs from the frozen Route B provenance")
    splits = read_json(manifest)["splits"]
    audit = {}
    for split in ("development", "parameters", "train_monitor", "train_remainder", "official_val"):
        historical = _split_members(splits, split)
        file_overlap, scene_overlap = names & historical, scenes & _scene_set(historical)
        if file_overlap or scene_overlap:
            raise ValueError(f"Test-dev overlaps {split}: filenames={sorted(file_overlap)}, "
                             f"scenes={sorted(scene_overlap)}")
        audit[split] = dict(images=len(historical), filename_overlap=0, scene_overlap=0)
    return dict(scene_count=len(scenes), scene_ids=sorted(scenes),
                splits_sha256=cohort["splits_sha256"], disjoint_from=audit)


def _method_rows(baselines: Sequence[Method], groups: Sequence[FusionGroup]) -> list[dict[str, Any]]:
    rows = [dict(method=b.name, scout=b.scout, scout_size=b.size, selector=None, mode=None,
                 sniper=None, fusion="single_pass", frozen_route=None) for b in baselines]
    for group in groups:
        route = group.route
        rows.extend(dict(method=group.name(variant), scout=route.scout, scout_size=route.size,
                         selector=route.selector, mode=route.mode, sniper=route.sniper, fusion=variant,
                         frozen_route=route.name if variant == "CTCF" and route.mode != "full_grid_640" else None)
                    for variant in group.variants)
    return rows


def _decode(gt: dict[str, Any], image: dict[str, Any]) -> NDArray[np.uint8]:
    path = image_path(gt, image)
    pixels = imread(path)
    if pixels is None or pixels.shape[:2] != (image["height"], image["width"]):
        raise ValueError(f"Cannot decode the expected image dimensions: {path}")
    return pixels


def _group_predictions(by_image: dict[int, NDArray[np.float64]], scorer: FinalQuality) -> Grouped:
    grouped = defaultdict(list)
    for identity, rows in by_image.items():
        for left, top, right, bottom, score, cls in rows.tolist():
            grouped[identity, scorer.class_map[int(cls)]].append((score, (left, top, right, bottom)))
    return grouped


def _full_point(scorer: FinalQuality, grouped: Grouped) -> COCOeval:
    with redirect_stdout(StringIO()):
        return _evaluate(scorer.truth, grouped, scorer.scales, RANGES[:2], [scorer.fusion.match_iou],
                         scorer.fusion.max_det, ap=False)


def _quality_report(
    gt: dict[str, Any], settings: dict[str, Any], configs: dict[str, FusionConfig],
    baselines: Sequence[Method], groups: Sequence[FusionGroup],
) -> dict[str, Any]:
    pipeline = ControlledPipeline(settings)
    scorer = FinalQuality(gt, settings, pipeline.fusion)
    cache: dict[str, dict[int, NDArray[np.float64]]] = defaultdict(dict)
    totals: Counter[str] = Counter()
    for index, image in enumerate(gt["images"], 1):
        identity = image["id"]
        pixels = _decode(gt, image)
        outputs, counts = pipeline.predict_frame(pixels, baselines, groups, configs)
        totals.update(counts)
        # Assess final geometry, since WBF and SCAHI can move a box into an ignore region.
        excluded = scorer.excluded_boxes(identity, FrameCache(pixels.shape[:2], outputs, {}, {}, {}))
        for method, rows in outputs.items():
            values = [(*row["xyxy"], row["confidence"], row["class_id"])
                      for row in rows if tuple(row["xyxy"]) not in excluded]
            cache[method][identity] = np.asarray(values, dtype=np.float64).reshape(-1, 6)
        if index % 25 == 0 or index == len(gt["images"]):
            print(f"Shared inference for {index}/{len(gt['images'])} images", flush=True)

    environment = _environment(pipeline)
    del pipeline
    torch.cuda.empty_cache()
    reference = _group_predictions(cache[REF.name], scorer)
    ref_point = scorer._point_by_band(scorer._point(reference, RANGES))
    del reference
    ref_tiny_fp = ref_point["tiny"]["fp_per_image"]
    ref_all_fp = ref_point["all"]["fp_per_image"]
    rows = _method_rows(baselines, groups)
    ap_backend = "faster_coco_eval" if find_spec("faster_coco_eval") else "pycocotools"
    for row in rows:
        method = row["method"]
        grouped = _group_predictions(cache.pop(method), scorer)
        point = scorer._point(grouped, RANGES)
        bands = scorer._point_by_band(point)
        row["tiny_matched"] = len(scorer.tiny_hits(point=point))
        del point
        full = _full_point(scorer, grouped)
        row.update(iso_fp_tiny_recall(full, ref_tiny_fp=ref_tiny_fp, ref_all_fp=ref_all_fp))
        del full
        if ap_backend == "faster_coco_eval":
            ap = scorer._ap(grouped, RANGES)
        else:
            with redirect_stdout(StringIO()):
                ap = _evaluate(scorer.truth, grouped, scorer.scales, RANGES, COCO_IOUS, MAX_DET, ap=True)
        for i, band in enumerate(BANDS):
            row.update({f"{band}_{key}": value for key, value in (bands[band] | _ap_stats(ap, i)).items()})
        row.update(mean_windows=totals[method] / len(gt["images"]),
                   ref_tiny_fp_per_image=ref_tiny_fp, ref_all_fp_per_image=ref_all_fp)
        del ap, grouped
        print(f"Scored {method}", flush=True)
    return dict(environment=environment, ap_backend=ap_backend, rows=rows,
                reference_budget=dict(method=REF.name, confidence=MATCH_CONF,
                                      tiny_fp_per_image=ref_tiny_fp, all_fp_per_image=ref_all_fp))


def _timing_report(
    gt: dict[str, Any], settings: dict[str, Any], configs: dict[str, FusionConfig],
    images: list[dict[str, Any]], *, baselines: Sequence[Method] = TEST_BASELINES,
    groups: Sequence[FusionGroup] = TIME_GROUPS, refine_configs: dict[str, FusionConfig] | None = None,
) -> dict[str, Any]:
    predict = dict(settings["predict"], conf=TIMING_CONF, max_det=TIMING_CAP)
    pipeline = ControlledPipeline(dict(settings, half=True, predict=predict, base_cap=TIMING_CAP,
                                       canvas_cap=TIMING_CAP), graphs=True)
    pipeline.fusion = replace(pipeline.fusion, max_det=TIMING_CAP)
    timing_configs = {name: replace(config, max_det=TIMING_CAP) for name, config in configs.items()
                      if config is not None}
    timing_refine = {name: replace(config, max_det=TIMING_CAP)
                     for name, config in (refine_configs or {}).items()}
    runs = [(b.name, (b,), ()) for b in baselines]
    runs.extend((group.name(variant), (), (replace(group, variants=(variant,)),))
                for group in groups for variant in group.variants)

    def run(
        pixels: NDArray[np.uint8], method: tuple[str, tuple[Method, ...], tuple[FusionGroup, ...]],
        trace: TimingTrace | None = None,
    ) -> tuple[int, int]:
        name, baselines, groups = method
        results, windows = pipeline.predict_frame(pixels, baselines, groups, timing_configs, trace=trace,
                                                  refine_configs=timing_refine)
        return sum(row["confidence"] >= TIMING_CONF for row in results[name]), windows[name]

    # Capture each model/input shape before measurement, including edge tile shapes.
    for image in images:
        pixels = _decode(gt, image)
        for method in runs:
            run(pixels, method)
    captures = pipeline.graph_cache.size
    for image in images[:settings["warmup"]]:
        pixels = _decode(gt, image)
        for method in runs:
            run(pixels, method)
    pipeline.sync()

    samples, traces = defaultdict(list), defaultdict(list)
    cuda = torch.cuda
    for repeat, image_index, image, methods in interleaved_schedule(images, runs, TIMING_REPEATS):
        for position, method in enumerate(methods):
            pipeline.sync()
            cuda.reset_peak_memory_stats(pipeline.device)
            start = perf_counter()
            pixels = _decode(gt, image)
            decoded = perf_counter()
            trace = TimingTrace([], [])
            detections, windows = run(pixels, method, trace)
            pipeline.sync()
            end = perf_counter()
            if pipeline.graph_cache.size != captures:
                raise RuntimeError("Unexpected CUDA Graph capture during a timed trial")
            times = dict(e2e_ms=(end - start) * 1000, decode_ms=(decoded - start) * 1000,
                         compute_ms=(end - decoded) * 1000,
                         gpu_forward_ms=sum(a.elapsed_time(b) for a, b in trace.events))
            name = method[0]
            samples[name].append(dict(image=image["file_name"], image_index=image_index, repeat=repeat,
                                      position=position, detections=detections, windows=windows, **times,
                                      peak_allocated_mib=cuda.max_memory_allocated(pipeline.device) / 2**20))
            traces[name].append(Counter(trace.calls))

    rows, trials = [], {}
    for name, *_ in runs:
        records = samples[name]
        trials[name] = records
        times = [{key: trial[key] for key in ("e2e_ms", "decode_ms", "compute_ms", "gpu_forward_ms")}
                 for trial in records]
        summary = pipeline.summarize(times, traces[name])
        stages = summary["stage_ms"]
        rows.append(dict(method=name, median_ms=summary["median_ms"], p90_ms=summary["p90_ms"],
                         compute_median_ms=stages["compute_ms"]["median"],
                         compute_p90_ms=stages["compute_ms"]["p90"],
                         gpu_forward_median_ms=stages["gpu_forward_ms"]["median"],
                         gflops=summary["gflops"], samples=summary["samples"],
                         peak_allocated_mib=max(trial["peak_allocated_mib"] for trial in records)))
    return dict(environment=_environment(pipeline), backend="pytorch_cuda_graph_fp16", rows=rows, trials=trials,
                graphs_captured=captures, total_capture_ms=pipeline.graph_cache.total_capture_ms(),
                e2e_includes_decode=True, peak_memory_includes_resident_weights_and_graphs=True)


def _existing_report(path: Path, protocol: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    report = read_json(path)
    if report["protocol"] != protocol:
        raise ValueError(f"Existing report belongs to a different frozen protocol: {path}")
    if not path.with_suffix(".csv").is_file():
        _write_table(path.with_suffix(".csv"), report["rows"])
    print(f"Reusing completed report {path}", flush=True)
    return True


def _publish(path: Path, protocol: dict[str, Any], result: dict[str, Any]) -> None:
    _write_json(path, dict(protocol=protocol, **result))
    _write_table(path.with_suffix(".csv"), result["rows"])
    print(f"Wrote {path} and {path.with_suffix('.csv')}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("controlled_val", "frozen_testdev", "all"), default="all")
    parser.add_argument("--t0-1280-weights", type=Path, default=DEFAULT_T0_1280)
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    args = parser.parse_args()

    lock, digest, configs, cohort = _validate_freeze()
    frozen = lock["settings"]
    strong = (ROOT / args.t0_1280_weights).resolve(strict=True)
    provenance = _baseline_provenance(strong, frozen)
    sniper = ROOT / frozen["weights"]["SniperNWD"]
    sniper_training = read_json(sniper.parent.parent / "training_manifest.json")
    if (sniper_training["ultralytics_args"]["seed"] != 42
            or sniper_training["checkpoint_sha256"] != frozen["weights_sha256"]["SniperNWD"]):
        raise ValueError("Controlled replay requires the frozen seed-42 SniperNWD checkpoint")
    settings = dict(frozen, half=False, weights=dict(frozen["weights"], T0_1280=str(strong)))
    config = settings["fusion"]
    if (config["match_conf"], config["match_iou"], config["max_det"], config["reference_size"]) != (
        MATCH_CONF, 0.5, MAX_DET, 640,
    ):
        raise ValueError("The working point, detection cap or reference scale differs from the frozen protocol")

    def verify_inputs(annotation_path: Path, annotation_sha: str) -> None:
        _check_freeze_unchanged(lock, digest)
        if sha256(annotation_path) != annotation_sha or _baseline_provenance(strong, frozen) != provenance:
            raise ValueError("Annotations or T0_1280 provenance changed during the run")

    def protocol(
        split: str, gt: dict[str, Any], annotation_sha: str,
        baselines: Sequence[Method], groups: Sequence[FusionGroup],
    ) -> dict[str, Any]:
        return dict(schema_version=1, split=split, image_count=len(gt["images"]), image_root=str(gt["image_root"]),
                    annotations_sha256=annotation_sha, route_b_freeze_sha256=digest, t0_1280=provenance,
                    lineup=_method_rows(baselines, groups), overlap=OVERLAP, grid_side=GRID_SIDE,
                    max_det=MAX_DET, confidence=MATCH_CONF, iou=config["match_iou"],
                    reference_size=config["reference_size"], tiny_side_exclusive=12,
                    tiny_fp_budgets=list(TINY_BUDGETS), all_fp_budgets=list(ALL_BUDGETS),
                    low_conf=settings["predict"]["conf"], source_nms_iou=settings["predict"]["iou"],
                    scout_nms_cap=settings["predict"]["max_det"], base_cap=settings["base_cap"],
                    canvas_nms_cap=settings["canvas_cap"], tile_nms_cap=settings["window_cap"],
                    dense_min_tau_splat=MIN_TAU_SPLAT, presets={key: asdict(value) for key, value in PRESETS.items()},
                    nms_iou=0.5, wbf_iou=0.55, wbf_skip_box_thr=0.001,
                    full_grid_ctcf="Use the family calibration for four windows at the full-grid budget.",
                    iso_fp_matching="COCO tiny-area true positives and false positives; "
                                    "all-area false positives for all-FP budgets; keep whole confidence ties.")

    if args.stage in ("controlled_val", "all"):
        path = DATA / "official_val.json"
        annotation_sha = sha256(path)
        gt = load_official_gt(cohort)
        if args.official_image_root is not None:
            gt["image_root"] = str(args.official_image_root.resolve(strict=True))
        specification = protocol("official_val", gt, annotation_sha, VAL_BASELINES, VAL_GROUPS)
        if not _existing_report(CONTROLLED_VAL, specification):
            result = _quality_report(gt, settings, configs, VAL_BASELINES, VAL_GROUPS)
            verify_inputs(path, annotation_sha)
            _publish(CONTROLLED_VAL, specification, result)
    if args.stage in ("frozen_testdev", "all"):
        annotation_sha = sha256(TESTDEV_GT)
        gt = _load_gt(TESTDEV_GT, 1610)
        independence = _independent_testdev(gt, cohort)
        if args.testdev_image_root is not None:
            gt["image_root"] = str(args.testdev_image_root.resolve(strict=True))
        specification = dict(protocol("official_test_dev", gt, annotation_sha, TEST_BASELINES, TEST_GROUPS),
                             independence=independence)
        ordered_images = sorted(gt["images"], key=lambda image: image["file_name"])
        sampled = random.Random(TIMING_SEED).sample(ordered_images, TIMING_IMAGES)
        timing_spec = dict(specification, lineup=_method_rows(TEST_BASELINES, TIME_GROUPS),
                           seed=TIMING_SEED, sampled_images=[image["file_name"] for image in sampled],
                           repeats=TIMING_REPEATS, confidence=TIMING_CONF, max_det=TIMING_CAP,
                           scout_nms_cap=TIMING_CAP, base_cap=TIMING_CAP, canvas_nms_cap=TIMING_CAP)
        has_summary = _existing_report(TESTDEV_SUMMARY, specification)
        has_timing = _existing_report(TESTDEV_TIMING, timing_spec)
        if not has_summary:
            result = _quality_report(gt, settings, configs, TEST_BASELINES, TEST_GROUPS)
            verify_inputs(TESTDEV_GT, annotation_sha)
            _publish(TESTDEV_SUMMARY, specification, result)
        if not has_timing:
            result = _timing_report(gt, settings, configs, sampled)
            verify_inputs(TESTDEV_GT, annotation_sha)
            _publish(TESTDEV_TIMING, timing_spec, result)


if __name__ == "__main__":
    main()
