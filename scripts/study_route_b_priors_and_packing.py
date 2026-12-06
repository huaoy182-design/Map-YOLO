"""Select a Route B crop pipeline on parameters and replay the frozen winner once."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from contextlib import contextmanager, redirect_stdout
from copy import copy
from dataclasses import asdict, dataclass, replace
from io import StringIO
from time import perf_counter

import numpy as np

from stage4_common import DATA, ROOT, gflops, image_path, imread, read_json, sha256

from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.evaluation import _Labels, _partition_predictions
from map_yolo.multires_sampling import make_response, select_windows
from map_yolo.scale_metrics import _ap_stats, _create_coco, _evaluate, _object_matches, _point_stats
from map_yolo.semantic_prior import build_prior, extract_p3_probs, p3_heatmaps, select_cluster_windows
from map_yolo.stage1_interface import draw_mask, operating_indices
from map_yolo.visdrone import CLASS_NAMES, effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation


OUT = ROOT / "runs/route_b/step2_priors_packing"
FROZEN = OUT / "frozen-route-b-step2.json"
OFFICIAL = OUT / "official_val.json"
CTCF_LOCK = ROOT / "runs/step1_ctcf/frozen-ctcf-config.json"
STAGE4_CONFIG = ROOT / "configs/stage4/stage1_corrected_operating_point.json"
MULTIRES = ROOT / "runs/multiresolution"
PARAM_SPLITS = {"stage4_50": (DATA / "parameters.json", 50),
                "multires_220": (MULTIRES / "parameter-split.json", 220)}
BANDS = ("all", "tiny", "small", "regular")
RANGES = [[0, np.inf], [0, np.nextafter(12**2, -np.inf)],
          [12**2, np.nextafter(24**2, -np.inf)], [24**2, np.inf]]
SCOUTS = ("T0_640", "T10")
TILES = {"sequential_4x640": None, "packed_640_fast": 304, "packed_672_native": 320, "packed_960_zoom": 464}
REALTIME_MEDIAN_MS = 35.0
PRIORS = (("residual_peak", 1.0), ("p3_sem_peak", 0.0), ("p3_sem_cluster", 0.0),
          ("hybrid_cluster", 0.0), ("hybrid_cluster", 0.25), ("hybrid_cluster", 0.5))


@dataclass(frozen=True)
class Trial:
    scout: str
    imgsz: int
    selector: str = "single_pass"
    alpha_res: float = 0.0
    inference: str = "single_pass"

    @property
    def name(self):
        tag = f"{self.scout}@{self.imgsz}"
        if self.selector == "single_pass":
            return tag
        prior = self.selector
        if prior == "hybrid_cluster":
            prior = f"{prior}_alpha{self.alpha_res:g}"
        return f"{tag}/{prior}/{self.inference}"


BASELINES = tuple(Trial("T0_640", size) for size in (640, 1280))
ROUTES = tuple(Trial(scout, 512, selector, alpha, mode) for scout in SCOUTS
               for selector, alpha in PRIORS for mode in TILES)


def _fusion_config(values):
    values = dict(values)
    if values["tau_by_budget"] is not None:
        values["tau_by_budget"] = {int(k): v for k, v in values["tau_by_budget"].items()}
    return FusionConfig(**values)


def _selection_settings(args):
    if not CTCF_LOCK.is_file():
        raise FileNotFoundError(f"Step 1 must publish an eligible parameters CTCF freeze at {CTCF_LOCK}")
    frozen = read_json(CTCF_LOCK)
    selected = frozen["selected"]["M3_ctcf_full"]
    if (frozen["schema_version"] != 1 or frozen["selection_split"] != "parameters"
            or "C-4" not in frozen["selection_methods"] or not selected["parameters_summary"]["eligible"]):
        raise ValueError("Step 1 CTCF lock must include an eligible parameters configuration for C-4")
    fusion = _fusion_config(selected["config"])
    legacy = frozen["evaluation_config"]
    stage4 = read_json(STAGE4_CONFIG)
    predict = dict(stage4["predict"])
    if (stage4["imgsz"] != 512 or predict.pop("mode") != "nms" or fusion.reference_size != 640
            or fusion.match_iou != 0.5 or fusion.match_conf != legacy["match_conf"]
            or (fusion.tau_by_budget is not None and 4 not in fusion.tau_by_budget)):
        raise ValueError("Frozen Stage 1 and Step 1 inputs do not match the Route B protocol")
    weights = {"T0_640": "runs/stage4/training/T0_640/weights/last.pt", "T10": stage4["weights"]}
    checksums = {}
    for name, path in weights.items():
        file = ROOT / path
        if not file.is_file():
            raise FileNotFoundError(file)
        checksums[name] = sha256(file)
    return dict(weights=weights, weights_sha256=checksums, ctcf_sha256=sha256(CTCF_LOCK),
                stage4_config_sha256=sha256(STAGE4_CONFIG), fusion=asdict(fusion),
                predict=predict, reliable_conf=stage4["interface"]["reliable_conf"],
                operating=stage4["interface"]["operating"], shrink=0.1,
                base_cap=legacy["base_cap"], crop_side=320, budget=4, gutter_px=32, gutter_tol_px=4.0,
                suppress_iou=legacy["window_iou"], peak_cell=legacy["focus_cell_original_px"],
                decay_factor=0.05, grid_stride=1, gamma=0.5, mask_suppress=1 - legacy["mask_score_factor"],
                residual=read_json(MULTIRES / "frozen-branches.json")["C"], blur_kernel=legacy["blur_kernel"],
                top_k=legacy["top_k"], coverage_fraction=legacy["coverage_fraction"],
                realtime_budget_median_ms=REALTIME_MEDIAN_MS,
                device=args.device or stage4["device"], half=args.half, repeats=args.repeats or 2,
                warmup=3 if args.warmup is None else args.warmup)


def _load_gt(path, count):
    gt = read_json(path)
    if len(gt["images"]) != count or len({row["id"] for row in gt["images"]}) != count:
        raise ValueError(f"Expected {count} distinct images in {path}")
    return gt


def _rows(detections, dx=0, dy=0):
    return [dict(xyxy=[float(x1) + dx, float(y1) + dy, float(x2) + dx, float(y2) + dy],
                 confidence=float(conf), class_id=int(cls)) for x1, y1, x2, y2, conf, cls in detections]


class Pipeline:
    def __init__(self, settings):
        import torch

        self.torch = torch
        self.cfg = settings
        self.device = torch.device(settings["device"])
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("The Route B timing protocol requires a CUDA device")
        self.fusion = _fusion_config(settings["fusion"])
        self.models = {}
        self.detectors = {}
        self.flops = {}

    def sync(self):
        self.torch.cuda.synchronize(self.device)

    def detector(self, model, imgsz):
        from ultralytics.data.augment import LetterBox
        from map_yolo.stage1 import Stage1Detector

        key = model, imgsz
        if key not in self.detectors:
            if model not in self.models:
                detector = Stage1Detector(ROOT / self.cfg["weights"][model], imgsz, str(self.device),
                                          half=self.cfg["half"], e2e=False)
                if (detector.names != dict(enumerate(CLASS_NAMES))
                        or tuple(int(stride) for stride in detector.head.stride) != (8, 16, 32)):
                    raise ValueError(f"{model} must use VisDrone class order and a P3/P4/P5 Detect head")
                self.models[model] = detector
            # Shapes share weights. Each wrapper owns its LetterBox settings.
            detector = copy(self.models[model])
            detector.imgsz = imgsz
            detector.letterbox = LetterBox((imgsz, imgsz), auto=True, stride=32)
            self.detectors[key] = detector
        return self.detectors[key]

    def infer(self, image, model, imgsz, stage, parts, calls, *, semantic=False, slots=1):
        from ultralytics.utils.nms import non_max_suppression
        from ultralytics.utils.ops import scale_boxes

        detector = self.detector(model, imgsz)
        start = perf_counter()
        prepared = detector.prepare(image)
        self.sync()
        pre = perf_counter()
        with self.torch.inference_mode():
            raw = detector.raw(prepared)
            self.sync()
            forward = perf_counter()
            probs, geometry = extract_p3_probs(raw, prepared, nc=detector.nc) if semantic else (None, None)
            extracted = perf_counter()
            predict = self.cfg["predict"]
            detections = non_max_suppression(raw, predict["conf"], predict["iou"],
                                             max_det=predict["max_det"] * slots,
                                             nc=detector.nc, max_time_img=1e3)[0]
            detections = detections.float().clone()
            detections[:, :4] = scale_boxes(prepared.input_shape, detections[:, :4], prepared.shape)
            rows = detections[:, :6].cpu().numpy()
        rows = rows[(rows[:, 2:4] > rows[:, :2]).all(axis=1)]
        parts[stage + "_preprocess_ms"] += (pre - start) * 1000
        parts[stage + "_forward_ms"] += (forward - pre) * 1000
        parts[stage + "_p3_extract_ms"] += (extracted - forward) * 1000 if semantic else 0.0
        parts[stage + "_nms_remap_ms"] += (perf_counter() - extracted) * 1000
        calls.append((stage, model, imgsz, prepared.input_shape))
        return rows, probs, geometry

    def predict(self, image, trial, parts, calls):
        cfg = self.cfg
        route = trial.selector != "single_pass"
        semantic = route and trial.alpha_res < 1
        stage = "scout" if route else "baseline"
        detections, probs, geometry = self.infer(image, trial.scout, trial.imgsz, stage, parts, calls,
                                                 semantic=semantic)
        if not route:
            return _rows(detections[:self.fusion.max_det]), [], []

        h, w = image.shape[:2]
        start = perf_counter()
        base = _rows(detections[:cfg["base_cap"]])
        sx, sy = effective_scales(w, h, self.fusion.reference_size)
        wh = detections[:, 2:4] - detections[:, :2]
        reliable = ((detections[:, 4] >= cfg["reliable_conf"])
                    & (wh[:, 0] * sx * wh[:, 1] * sy >= 24**2))
        boxes = detections[reliable, :4]
        mask = draw_mask(image.shape, boxes, kind="shrink", shrink=cfg["shrink"]) if len(boxes) else None
        parts["reliable_mask_ms"] = (perf_counter() - start) * 1000

        residual = None
        if trial.alpha_res > 0:
            residual_cfg = cfg["residual"]
            residual, stages = make_response(image, residual_cfg["method"], residual_cfg["size"],
                                              cfg["blur_kernel"], cfg["top_k"])
            parts.update({f"residual_{key}": value for key, value in stages.items()})
        settings = dict(limit=cfg["budget"], side=cfg["crop_side"], suppress_iou=cfg["suppress_iou"],
                        cell=cfg["peak_cell"])
        if semantic:
            start = perf_counter()
            p_obj, _ = p3_heatmaps(probs, geometry)
            prior = build_prior(p_obj, residual=residual, alpha_res=trial.alpha_res, gamma=cfg["gamma"],
                                reliable_mask=mask, mask_suppress=cfg["mask_suppress"])
            parts["prior_ms"] = (perf_counter() - start) * 1000
            start = perf_counter()
            windows = select_cluster_windows(prior, image.shape, **settings, decay_factor=cfg["decay_factor"],
                                             grid_stride=cfg["grid_stride"],
                                             method="peak" if trial.selector == "p3_sem_peak" else "cluster")
        else:
            start = perf_counter()
            windows, _ = select_windows(residual, image.shape, **settings, soft_mask=mask,
                                        mask_factor=1 - cfg["mask_suppress"])
        parts["select_ms"] = (perf_counter() - start) * 1000

        local = []
        tile = TILES[trial.inference]
        if windows and tile is not None:
            start = perf_counter()
            canvas, layout = pack_windows_canvas(image, windows, tile_px=tile, gutter_px=cfg["gutter_px"])
            parts["pack_ms"] = (perf_counter() - start) * 1000
            packed, _, _ = self.infer(canvas, "T0_640", max(canvas.shape[:2]), "sniper", parts, calls,
                                      slots=len(windows))
            start = perf_counter()
            local = unpack_canvas_detections(packed, layout, gutter_tol_px=cfg["gutter_tol_px"])
            local = [rows[:cfg["predict"]["max_det"]] for rows in local]
            parts["unpack_ms"] = (perf_counter() - start) * 1000
        elif windows:
            for x1, y1, x2, y2 in windows:
                crop, _, _ = self.infer(image[y1:y2, x1:x2], "T0_640", 640, "sniper", parts, calls)
                start = perf_counter()
                local.append(_rows(crop, dx=x1, dy=y1))
                parts["unpack_ms"] += (perf_counter() - start) * 1000

        start = perf_counter()
        fused = fuse_ctcf(base, local, windows, (h, w), budget=cfg["budget"], config=self.fusion)
        parts["fusion_ms"] = (perf_counter() - start) * 1000
        return fused, base, windows

    def benchmark(self, gt, trial):
        frames = [(row, image_path(gt, row)) for row in gt["images"]]
        samples, traces, predictions, scouts, windows = [], [], {}, {}, {}
        self.detector(trial.scout, trial.imgsz)
        if trial.selector != "single_pass":
            # Load shared Sniper weights before timing. Warmup uses the actual canvas shapes.
            self.detector("T0_640", 640)
        for _, path in frames[:self.cfg["warmup"]]:
            image = imread(path)
            if image is None:
                raise OSError(f"Cannot decode {path}")
            self.predict(image, trial, defaultdict(float), [])
        for repeat in range(self.cfg["repeats"]):
            order = frames if repeat % 2 == 0 else reversed(frames)
            for frame, path in order:
                self.sync()
                start = perf_counter()
                image = imread(path)
                if image is None or image.shape[:2] != (frame["height"], frame["width"]):
                    raise ValueError(f"Missing image or annotation size mismatch: {path}")
                parts = defaultdict(float, decode_ms=(perf_counter() - start) * 1000)
                calls = []
                result, base, crops = self.predict(image, trial, parts, calls)
                self.sync()
                samples.append(dict(parts, e2e_ms=(perf_counter() - start) * 1000))
                traces.append(Counter(calls))
                if repeat == 0:
                    identity = frame["id"]
                    predictions[identity], scouts[identity], windows[identity] = result, base, crops
        timing = self.summarize(samples, traces)
        return predictions, scouts, windows, timing

    def summarize(self, samples, traces):
        def stats(values):
            return dict(median=float(np.median(values)), p90=float(np.percentile(values, 90)))

        columns = sorted({key for row in samples for key in row if key != "e2e_ms"})
        stages = {key: stats([row.get(key, 0) for row in samples]) for key in columns}
        totals, passes = [], defaultdict(list)
        call_types = set().union(*(trace.keys() for trace in traces))
        for _, model, imgsz, shape in sorted(call_types):
            key = model, shape
            if key not in self.flops:
                self.flops[key] = gflops(self.detector(model, imgsz), shape)
        roles = sorted({stage for stage, *_ in call_types})
        for trace in traces:
            totals.append(sum(self.flops[model, shape] * count for (_, model, _, shape), count in trace.items()))
            for role in roles:
                passes[role].append(sum(count for key, count in trace.items() if key[0] == role))
        elapsed = stats([row["e2e_ms"] for row in samples])
        return dict(median_ms=elapsed["median"], p90_ms=elapsed["p90"], samples=len(samples),
                    meets_realtime_budget=elapsed["median"] <= self.cfg["realtime_budget_median_ms"],
                    stage_ms=stages, gflops=float(np.mean(totals)), gflops_distribution=stats(totals),
                    forwards_by_role={stage: stats(counts) for stage, counts in passes.items()},
                    nms_calls_by_role={stage: stats(counts) for stage, counts in passes.items()})


class Quality:
    def __init__(self, gt, settings, fusion):
        self.gt = gt
        self.cfg = settings
        self.fusion = fusion
        self.class_map = {i: i + 1 for i in range(len(CLASS_NAMES))}
        clean, _, _ = prepare_visdrone_evaluation(gt, {}, category_id_map=self.class_map)
        self.labels = _Labels(clean)
        self.scales = {i: effective_scales(w, h, fusion.reference_size)
                       for i, (w, h) in self.labels.sizes.items()}
        with redirect_stdout(StringIO()):
            self.truth = _create_coco(self.labels, self.scales)
        self.tiny = defaultdict(list)
        for ann in self.truth.anns.values():
            if not ann["iscrowd"] and ann["area"] <= RANGES[1][1]:
                self.tiny[ann["image_id"]].append(ann)

    def _working(self, predictions):
        groups, _ = _partition_predictions(self.labels, predictions, None)
        return _evaluate(self.truth, groups, self.scales, RANGES, [self.fusion.match_iou],
                         self.fusion.max_det, ap=False)

    def _at_fixed_conf(self, predictions):
        return {i: [row for row in rows if row["confidence"] >= self.fusion.match_conf]
                for i, rows in predictions.items()}

    def _at_stage4_conf(self, predictions):
        work = {}
        for identity, rows in predictions.items():
            w, h = self.labels.sizes[identity]
            boxes = np.asarray([(*r["xyxy"], r["confidence"]) for r in rows]).reshape(-1, 5)
            keep = operating_indices(boxes, (h, w), **self.cfg["operating"])
            work[identity] = [row for row, accepted in zip(rows, keep) if accepted]
        return work

    def _point_by_band(self, point):
        result = {}
        for name, area in zip(BANDS, RANGES):
            row = _point_stats(point, area)
            result[name] = dict(row, fp_per_image=row["false_positives"] / len(self.labels.sizes))
        return result

    def score(self, predictions, scouts, windows, *, route):
        from evaluate_stage3_benchmark import _fast_ap
        from study_multires import coverage

        groups = {"ap": predictions}
        if route:
            groups["scout"] = self._at_fixed_conf(scouts)
        _, mapped, _ = prepare_visdrone_evaluation(self.gt, groups, category_id_map=self.class_map)
        lower, _ = _partition_predictions(self.labels, mapped["ap"], None)
        with redirect_stdout(StringIO()):
            point = self._working(self._at_fixed_conf(mapped["ap"]))
            stage4 = self._working(self._at_stage4_conf(mapped["ap"]))
            ap = _fast_ap(self.truth, lower, self.scales, RANGES, self.fusion.max_det)
            scout = self._working(mapped["scout"]) if route else None
        result = self._point_by_band(point)
        for j, band in enumerate(BANDS):
            result[band].update(_ap_stats(ap, j))
        quality = dict(bands=result, stage4_operating=self._point_by_band(stage4), tiny_missed_coverage=None)
        if route:
            prior_hits = _object_matches(scout, RANGES[0], self.fusion.match_iou)
            final_hits = _object_matches(point, RANGES[0], self.fusion.match_iou)
            missed = covered = recovered = lost = total = 0
            for identity, annotations in self.tiny.items():
                targets = [a for a in annotations if a["id"] not in prior_hits]
                total += len(annotations)
                missed += len(targets)
                covered += int(coverage(targets, windows[identity], self.cfg["coverage_fraction"]).sum())
                recovered += sum(a["id"] in final_hits for a in targets)
                lost += sum(a["id"] in prior_hits and a["id"] not in final_hits for a in annotations)
            quality["tiny_missed_coverage"] = dict(rate=covered / missed if missed else None,
                                                   scout_missed=missed, covered=covered, total_tiny=total,
                                                   recovered=recovered, lost=lost,
                                                   mean_windows=float(np.mean([len(v) for v in windows.values()])))
        return quality


def _objectives(row):
    bands = row["quality"]["bands"]
    return bands["tiny"]["ap50_95"], bands["all"]["ap50_95"], -row["timing"]["median_ms"]


def _frontier(rows):
    points = {name: _objectives(row) for name, row in rows.items() if "alias_of" not in row}
    if not points or any(None in values for values in points.values()):
        raise ValueError("Pareto selection requires defined tiny AP and overall AP")
    return [name for name, values in points.items()
            if not any(other != values and all(a >= b for a, b in zip(other, values))
                       for other in points.values())]


def _route_winner(rows, frontier):
    values = np.asarray([_objectives(rows[name]) for name in frontier])
    ideal = values.max(axis=0)
    span = ideal - values.min(axis=0)
    shortfall = (ideal - values) / np.where(span > 0, span, 1)
    distance = (shortfall**2).sum(axis=1)
    return min(zip(frontier, distance), key=lambda item: (
        item[1], *(-v for v in _objectives(rows[item[0]])), item[0]))[0]


def _replay_trials(winner):
    packed = tuple(replace(winner, inference=mode) for mode, tile in TILES.items() if tile is not None)
    return (*BASELINES, *packed) if winner in packed else (*BASELINES, winner, *packed)


def _write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_csv(path, methods):
    rows = []
    for name, row in methods.items():
        quality, timing = row["quality"], row["timing"]
        flat = dict(name=name, alias_of=row.get("alias_of"), median_ms=timing["median_ms"],
                    p90_ms=timing["p90_ms"], gflops=timing["gflops"],
                    meets_realtime_budget=timing["meets_realtime_budget"])
        for band in BANDS:
            primary = quality["bands"][band]
            secondary = quality["stage4_operating"][band]
            flat.update({f"{band}_{k}": primary[k] for k in ("ap50_95", "ap50", "recall", "fp_per_image")})
            flat.update({f"{band}_stage4_{k}": secondary[k] for k in ("recall", "fp_per_image")})
        if coverage := quality["tiny_missed_coverage"]:
            flat.update({f"tiny_coverage_{k}": value for k, value in coverage.items()})
        rows.append(flat)
    temporary = path.with_suffix(".csv.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _run(gt, settings, trials):
    pipeline = Pipeline(settings)
    quality = Quality(gt, settings, pipeline.fusion)
    methods = {}
    for trial in trials:
        if trial.selector == "hybrid_cluster" and trial.alpha_res == 0:
            alias = Trial(trial.scout, trial.imgsz, "p3_sem_cluster", 0.0, trial.inference).name
            if alias in methods:
                methods[trial.name] = dict(methods[alias], trial=asdict(trial), alias_of=alias)
                continue
        print(f"Running {trial.name} on {len(gt['images'])} images", flush=True)
        predictions, scouts, windows, timing = pipeline.benchmark(gt, trial)
        route = trial.selector != "single_pass"
        methods[trial.name] = dict(trial=asdict(trial), timing=timing,
                                   quality=quality.score(predictions, scouts, windows, route=route))
        del predictions, scouts, windows
    torch = pipeline.torch
    environment = dict(gpu=torch.cuda.get_device_name(pipeline.device), torch=str(torch.__version__),
                       cuda=torch.version.cuda)
    return methods, environment


def selection(args):
    if FROZEN.exists():
        raise FileExistsError(f"Route B parameters are already locked in {FROZEN}")
    settings = _selection_settings(args)
    path, count = PARAM_SPLITS[args.param_split]
    gt = _load_gt(path, count)
    methods, environment = _run(gt, settings, (*BASELINES, *ROUTES))
    route_frontier = _frontier({trial.name: methods[trial.name] for trial in ROUTES})
    winner = _route_winner(methods, route_frontier)
    official_trials = [trial.name for trial in _replay_trials(Trial(**methods[winner]["trial"]))]
    protocol = dict(objectives=["maximize tiny AP50:95", "maximize overall AP50:95", "minimize median CUDA E2E ms"],
                    winner_rule="minimum range-normalized Euclidean distance to the ideal of the route frontier",
                    tie_breaks=["tiny AP50:95", "overall AP50:95", "median CUDA E2E ms", "trial name"],
                    realtime_budget_median_ms=settings["realtime_budget_median_ms"],
                    official_rule="baselines, Route B winner, and every packed mode with the winning Scout and selector")
    report = OUT / f"selection-{args.param_split}.json"
    _write_csv(report.with_suffix(".csv"), methods)
    _write_json(report, dict(split="parameters", param_split=args.param_split, images=count,
                             annotations_sha256=sha256(path), settings=settings, environment=environment,
                             protocol=protocol, route_frontier=route_frontier, overall_frontier=_frontier(methods),
                             winner=winner, official_trials=official_trials, methods=methods))
    if args.param_split == "multires_220":
        _write_json(FROZEN, dict(schema_version=2, selection_split="parameters", param_split=args.param_split,
                                 selection_images=count, selection_sha256=sha256(report), protocol=protocol,
                                 winner=methods[winner]["trial"], route_frontier=route_frontier, settings=settings,
                                 official_trials=[methods[name]["trial"] for name in official_trials]))
        print(f"Frozen {winner} in {FROZEN}", flush=True)
    else:
        print(f"Provisional winner {winner}. Full lock uses --param-split multires_220.", flush=True)


def official_val():
    if not FROZEN.is_file():
        raise FileNotFoundError(f"Run selection with --param-split multires_220 to create {FROZEN}")
    lock = read_json(FROZEN)
    if (lock["schema_version"] != 2 or lock["selection_split"] != "parameters"
            or lock["param_split"] != "multires_220" or lock["selection_images"] != 220):
        raise ValueError("Official evaluation requires a full parameters freeze that includes the packed replay trials")
    winner = Trial(**lock["winner"])
    official_trials = tuple(Trial(**trial) for trial in lock["official_trials"])
    report = OUT / "selection-multires_220.json"
    if sha256(report) != lock["selection_sha256"]:
        raise ValueError("The full parameters report changed after selection")
    selection_report = read_json(report)
    if (winner not in ROUTES or winner.name != selection_report["winner"]
            or winner.name not in lock["route_frontier"] or lock["route_frontier"] != selection_report["route_frontier"]
            or lock["settings"] != selection_report["settings"] or lock["protocol"] != selection_report["protocol"]
            or official_trials != _replay_trials(winner)
            or [trial.name for trial in official_trials] != selection_report["official_trials"]
            or any(asdict(trial) != selection_report["methods"][trial.name]["trial"] for trial in official_trials)):
        raise ValueError("Frozen Route B trials do not match the full parameters study")
    frozen_sha = sha256(FROZEN)
    output = OFFICIAL
    if output.exists():
        recorded = read_json(output)
        if recorded["frozen_sha256"] != frozen_sha:
            raise ValueError("Recorded official results belong to a different freeze")
        if not output.with_suffix(".csv").is_file():
            _write_csv(output.with_suffix(".csv"), recorded["methods"])
        print(f"Official replay already recorded in {output}", flush=True)
        return
    settings = lock["settings"]
    for name, path in settings["weights"].items():
        if sha256(ROOT / path) != settings["weights_sha256"][name]:
            raise ValueError(f"Checkpoint changed after parameters selection: {name}")

    # The official annotation path is only resolved after validating the freeze.
    path = DATA / "official_val.json"
    gt = _load_gt(path, 548)
    methods, environment = _run(gt, settings, official_trials)
    if sha256(FROZEN) != frozen_sha:
        raise ValueError("Route B freeze changed during official evaluation")
    _write_json(output, dict(split="official_val", images=548, annotations_sha256=sha256(path),
                             frozen_sha256=frozen_sha, winner=winner.name, settings=settings,
                             protocol=lock["protocol"], official_trials=[trial.name for trial in official_trials],
                             environment=environment, methods=methods))
    _write_csv(output.with_suffix(".csv"), methods)
    print(f"Frozen confirmation recorded in {output}", flush=True)


@contextmanager
def _run_lock():
    marker = OUT / "study.lock"
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"{os.getpid()}\n")
    try:
        yield
    finally:
        marker.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("selection", "official_val"), required=True)
    parser.add_argument("--param-split", choices=tuple(PARAM_SPLITS),
                        help="Selection only. Defaults to stage4_50. Choose multires_220 to freeze.")
    parser.add_argument("--device", help="Selection only. Defaults to the frozen Stage 4 CUDA device.")
    parser.add_argument("--half", action="store_true", help="Select and freeze FP16 for all trials.")
    parser.add_argument("--repeats", type=int, help="Selection timing repeats per image. Default 2.")
    parser.add_argument("--warmup", type=int, help="Selection warmup images per trial. Default 3.")
    args = parser.parse_args()
    if (args.repeats is not None and args.repeats < 1) or (args.warmup is not None and args.warmup < 0):
        parser.error("--repeats must be positive and --warmup must be nonnegative")
    if args.stage == "official_val" and any(v is not None for v in
                                           (args.param_split, args.device, args.repeats, args.warmup)):
        parser.error("official_val uses the frozen split, device and timing settings")
    if args.stage == "official_val" and args.half:
        parser.error("official_val uses frozen precision")
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(OUT / "runtime")
    with _run_lock():
        if args.stage == "selection":
            args.param_split = args.param_split or "stage4_50"
            selection(args)
        else:
            official_val()


if __name__ == "__main__":
    main()
