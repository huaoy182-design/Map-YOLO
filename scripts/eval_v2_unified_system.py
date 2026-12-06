"""Evaluate Map-YOLO v2 on VisDrone and native/stitched DOTA-v1.0 validation scenes."""

from __future__ import annotations

import argparse
import csv
import random
from collections import Counter
from copy import copy
from dataclasses import asdict, dataclass, replace
from math import isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from stage4_common import DATA, ROOT, imread, read_json, save_json, sha256
from benchmark_controlled_fusion_and_testdev import TESTDEV_GT, _decode, _independent_testdev
from benchmark_dota_cross_dataset import (
    DATA_ROOT as DOTA_ROOT,
    SCORE_THRESHOLD,
    TINY_AREA,
    DotaImage,
    evaluate_vehicles,
    load_cohort,
    obb_to_hbb,
    remap_vehicles,
)
from benchmark_external_baselines import fuse_sahi_nms, load_official_gt
from run_route_b_final_benchmark import (
    ROUTES,
    FinalPipeline,
    FinalQuality,
    FrameCache,
    _load_gt,
    _rows,
    _validate_freeze,
    selection_cohort,
)
from map_yolo.benchmark_windows import sahi_windows
from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import fuse_ctcf
from map_yolo.ctcf_refine_v2 import SoftRefineConfig, fuse_ctcf_refine_v2
from map_yolo.dynamic_budget import DynamicBudgetPolicy, canvas_utilities, unnormalized_p3_marginal_gains
from map_yolo.stage1 import Stage1Detector
from map_yolo.visdrone import CLASS_NAMES
from study_route_b_priors_and_packing import TILES


OUT = ROOT / "runs/v2_research/unified_system"
FROZEN_POLICIES = ROOT / "runs/v2_research/p3_dynamic_budget/frozen-dynamic-policies.json"
ROUTE = ROUTES[7]  # Frozen RB8 P3 cluster selector and pack960 geometry.
V1 = "Sniper_NWD_v1"
P345 = "Sniper_P345_Decoupled_NWDTAL"
P234 = "Sniper_P234_Decoupled_NWDTAL"
CHECKPOINTS = (V1, P345, P234)
FUSIONS = ("CTCF", "CTCF_Refine_v2", "NMS")
REFINE = SoftRefineConfig(alpha=0.5, refine_iou=0.65, refine_conf_margin=-0.05, min_cut_px=0.0)
LAMBDAS = (0.12, 0.05)
CANVAS_SIZE = 960
SEED = 42
MIB = 1024**2


class UnifiedPipeline(FinalPipeline):
    def detector(self, model, imgsz):
        """Load through YOLO via Stage1Detector, using the checkpoint's own stride."""
        from ultralytics.data.augment import LetterBox

        key = model, imgsz
        if key not in self.detectors:
            if model not in self.models:
                detector = Stage1Detector(ROOT / self.cfg["weights"][model], imgsz, str(self.device),
                                          half=self.cfg["half"], e2e=False)
                if detector.names != dict(enumerate(CLASS_NAMES)):
                    raise ValueError(f"{model} must use the VisDrone class order")
                self.models[model] = detector
            detector = copy(self.models[model])
            detector.letterbox = LetterBox((imgsz, imgsz), auto=True, stride=detector.stride)
            detector.imgsz = imgsz
            self.detectors[key] = detector
        return self.detectors[key]

    def scout(self, pixels, *, utility=False):
        shape = pixels.shape[:2]
        rows, p_obj = self.infer_frame_input(pixels, ROUTE.scout, ROUTE.size, "scout", None, None,
                                            cap=self.cfg["predict"]["max_det"], semantic=True)
        reliable, reference_side = self._reliable(rows, shape, None)
        windows = self._select(ROUTE, shape, rows, p_obj, reliable, reference_side, None, None)
        budget = self.cfg["budget"]
        if len(windows) < budget:
            grid, _ = sahi_windows(shape, side=self.cfg["crop_side"], overlap=self.cfg["sahi_overlap"],
                                   budget=budget + len(windows))
            windows = list(dict.fromkeys((*windows, *grid)))[:budget]
        gains = unnormalized_p3_marginal_gains(p_obj, windows, shape, reliable_boxes=reliable) if utility else ()
        return _rows(rows[:self.cfg["base_cap"]]), windows, gains

    def locals(self, pixels, model, windows):
        local = []
        for start in range(0, len(windows), 4):
            canvas, layout = pack_windows_canvas(pixels, windows[start:start + 4],
                                                 tile_px=TILES[ROUTE.mode], gutter_px=self.cfg["gutter_px"])
            if canvas.shape[:2] != (CANVAS_SIZE, CANVAS_SIZE):
                # Keep partial canvases at the same network scale without moving any slot.
                padded = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 114, dtype=canvas.dtype)
                padded[:canvas.shape[0], :canvas.shape[1]] = canvas
                canvas = padded
            rows, _ = self.infer_frame_input(canvas, model, CANVAS_SIZE, "sniper", None, None,
                                             cap=self.cfg["canvas_cap"])
            slots = unpack_canvas_detections(rows, layout, gutter_tol_px=self.cfg["gutter_tol_px"])
            local.extend(slot[:self.cfg["window_cap"]] for slot in slots)
        return local


def fuse(method, base, local, windows, shape, budget, config):
    if method == "NMS":
        return fuse_sahi_nms(base, local, iou_thr=0.50, max_det=config.max_det)
    if method == "CTCF_Refine_v2":
        return fuse_ctcf_refine_v2(base, local, windows, shape, budget=budget, config=config, soft_cfg=REFINE)
    return fuse_ctcf(base, local, windows, shape, budget=budget, config=config)


def load_policies(path):
    policies = {}
    for entry in read_json(path)["policies"]:
        policy = DynamicBudgetPolicy(**entry["policy"])
        if policy.lam in LAMBDAS:
            if policy.lam in policies:
                raise ValueError(f"Duplicate frozen lambda {policy.lam} in {path}")
            policies[policy.lam] = policy
    if set(policies) != set(LAMBDAS):
        raise ValueError(f"Expected frozen lambdas {LAMBDAS} in {path}")
    return policies


def dynamic_budget(policy, gains, *, third_canvas=False):
    budget = policy.decide(*canvas_utilities(gains))
    # The VisDrone lock has two thresholds. Continue with its second threshold on DOTA.
    if third_canvas and budget == 8 and len(gains) >= 12 and sum(gains[8:12]) >= policy.tau_c2:
        return 12
    return budget


def publish(stem, rows, **metadata):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{stem}.csv"
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    save_json(path.with_suffix(".json"), dict(rows=rows, **metadata))
    print(f"Saved {path}", flush=True)


def visdrone_quality(gt, split, settings, config, checkpoints, fusions, *, policies=None):
    pipeline = UnifiedPipeline(dict(settings, half=False, budget=8 if policies else 4))
    scorer = FinalQuality(gt, settings, config)
    specs = ([(checkpoints[0], FUSIONS[1], f"Dynamic_lam_{lam:.2f}", policies[lam]) for lam in LAMBDAS]
             if policies else [(model, method, "Fixed_K4", None) for model in checkpoints for method in fusions])
    predictions = {spec[:3]: {} for spec in specs}
    ks = {key: Counter() for key in predictions}
    used = Counter()

    for index, image in enumerate(gt["images"], 1):
        identity = image["id"]
        pixels = _decode(gt, image)
        shape = pixels.shape[:2]
        base, windows, gains = pipeline.scout(pixels, utility=policies is not None)
        budgets = [dynamic_budget(policy, gains) if policy else 4 for _, _, _, policy in specs]
        local = {model: pipeline.locals(pixels, model, windows[:max(budgets)]) for model in checkpoints}
        outputs = {}
        for (model, method, label, _), budget in zip(specs, budgets):
            key = model, method, label
            selected = windows[:budget]
            outputs[key] = fuse(method, base, local[model][:budget], selected, shape, budget, config)
            ks[key][budget] += 1
            used[key] += len(selected)
        excluded = scorer.excluded_boxes(identity, FrameCache(shape, outputs, {}, {}, {}))
        for key, rows in outputs.items():
            predictions[key].update(scorer.grouped(identity, rows, excluded))
        if index % 100 == 0 or index == len(gt["images"]):
            print(f"VisDrone {split} {index}/{len(gt['images'])}", flush=True)

    results = []
    images = len(gt["images"])
    for model, method, label, policy in specs:
        key = model, method, label
        bands = scorer.summary(predictions.pop(key))["bands"]
        results.append(dict(split=split, images=images, checkpoint=model, fusion=method, method=label,
                            all_ap50_95=bands["all"]["ap50_95"], tiny_ap50_95=bands["tiny"]["ap50_95"],
                            tiny_ap50=bands["tiny"]["ap50"], tiny_recall=bands["tiny"]["recall"],
                            mean_windows=used[key] / images, **{f"frac_k{k}": ks[key][k] / images for k in (0, 4, 8)},
                            **(asdict(policy) if policy else {})))
    return results


def paired_forward(settings):
    """Pair FP16 forward-only CUDA event timings and measure each model's isolated VRAM."""
    device = torch.device(settings["device"])
    settings = dict(settings, half=True)
    peaks, strides = {}, {}
    pixels = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 114, dtype=np.uint8)
    for model in (P345, P234):
        torch.cuda.reset_peak_memory_stats(device)
        pipeline = UnifiedPipeline(settings)
        detector = pipeline.detector(model, CANVAS_SIZE)
        prepared = detector.prepare(pixels)
        for _ in range(3):
            detector.raw(prepared)
        pipeline.sync()
        torch.cuda.reset_peak_memory_stats(device)
        detector.raw(prepared)
        pipeline.sync()
        peaks[model] = torch.cuda.max_memory_allocated(device) / MIB
        strides[model] = [int(s) for s in detector.head.stride]
        del prepared, detector, pipeline
        torch.cuda.empty_cache()

    pipeline = UnifiedPipeline(settings)
    models = {model: pipeline.detector(model, CANVAS_SIZE) for model in (P345, P234)}
    prepared = models[P345].prepare(pixels)
    for detector in models.values():
        for _ in range(3):
            detector.raw(prepared)
    pipeline.sync()
    samples = {model: [] for model in models}
    for pair in range(30):
        order = (P345, P234) if pair % 2 == 0 else (P234, P345)
        for model in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(device))
            models[model].raw(prepared)
            end.record(torch.cuda.current_stream(device))
            end.synchronize()
            samples[model].append(start.elapsed_time(end))
    return [dict(checkpoint=model, strides=strides[model], input_px=CANVAS_SIZE, precision="fp16", pairs=30,
                 median_forward_ms=float(np.median(samples[model])), p90_forward_ms=float(np.percentile(samples[model], 90)),
                 peak_vram_mib=peaks[model]) for model in samples]


@dataclass(frozen=True)
class DotaScene:
    name: str
    shape: tuple[int, int]
    sources: tuple[tuple[DotaImage, int, int], ...]
    boxes: np.ndarray

    def pixels(self):
        if len(self.sources) == 1:
            return dota_pixels(self.sources[0][0])
        scene = np.full((*self.shape, 3), 114, dtype=np.uint8)
        for item, x, y in self.sources:
            h, w = item.shape
            scene[y:y + h, x:x + w] = dota_pixels(item)
        return scene

    def manifest(self):
        area = (self.boxes[:, 2:] - self.boxes[:, :2]).prod(axis=1)
        return dict(scene=self.name, width=self.shape[1], height=self.shape[0], vehicles=len(area),
                    tiny_vehicles=int(np.count_nonzero(area <= TINY_AREA)), vehicle_boxes_xyxy=self.boxes.tolist(),
                    sources=[dict(file=item.path.name, width=item.shape[1], height=item.shape[0], x=x, y=y)
                             for item, x, y in self.sources])


def dota_pixels(item):
    pixels = imread(item.path)
    if pixels is None or pixels.shape[:2] != item.shape:
        raise ValueError(f"Cannot decode the expected image dimensions: {item.path}")
    return pixels


def stitch_dota(root):
    tiny_tiles, other_vehicles, background = [], [], []
    for path in sorted((root / "images/val").iterdir()):
        if path.suffix.lower() not in {".jpg", ".png"}:
            continue
        with Image.open(path) as image:
            w, h = image.size
        if not (2000 <= w <= 4500 and 2000 <= h <= 4500):
            continue
        labels = root / "labels/val" / f"{path.stem}.txt"
        boxes = [box for line in labels.read_text(encoding="utf-8").splitlines()
                 if (box := obb_to_hbb(line, w, h)) is not None]
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        tile = DotaImage(path, (h, w), boxes)
        if np.any((boxes[:, 2:] - boxes[:, :2]).prod(axis=1) <= TINY_AREA):
            tiny_tiles.append(tile)
        elif len(boxes):
            other_vehicles.append(tile)
        else:
            background.append(tile)

    rng = random.Random(SEED)
    rng.shuffle(tiny_tiles)
    rng.shuffle(other_vehicles)
    groups = [[] for _ in range(12)]
    vehicle_tiles = tiny_tiles + other_vehicles
    for index, tile in enumerate(vehicle_tiles[:48]):
        groups[index % len(groups)].append(tile)
    available = background + vehicle_tiles[48:]
    if len(available) + min(len(vehicle_tiles), 48) < 48:
        raise ValueError("DOTA validation needs 48 distinct eligible tiles for 12 scenes")

    scenes = []
    for index, group in enumerate(groups):
        for _ in range(1000):
            extras = rng.sample(available, 4 - len(group))
            tiles = group + extras
            rng.shuffle(tiles)
            tl, tr, bl, br = (tile.shape for tile in tiles)
            left, top = max(tl[1], bl[1]), max(tl[0], tr[0])
            w, h = left + max(tr[1], br[1]), top + max(bl[0], br[0])
            if 4096 <= w <= 8192 and 4096 <= h <= 8192:
                break
        else:
            raise ValueError("Could not compose another 4096–8192 px scene from the remaining DOTA tiles")
        sources, translated = [], []
        for tile, (x, y) in zip(tiles, ((0, 0), (left, 0), (0, top), (left, top))):
            sources.append((tile, x, y))
            translated.append(tile.boxes + (x, y, x, y))
        used = {tile.path for tile in extras}
        available = [tile for tile in available if tile.path not in used]
        scenes.append(DotaScene(f"UltraHD_{index + 1:02d}", (h, w), tuple(sources), np.concatenate(translated)))
    return scenes


@dataclass(frozen=True)
class DotaMethod:
    name: str
    checkpoint: str
    imgsz: int | None = None
    policy: DynamicBudgetPolicy | None = None

    def predict(self, pipeline, pixels, config):
        if self.imgsz is not None:
            rows, _ = pipeline.infer_frame_input(pixels, self.checkpoint, self.imgsz, "baseline", None, None,
                                                 cap=config.max_det)
            return _rows(rows), 0, 0

        base, windows, gains = pipeline.scout(pixels, utility=self.policy is not None)
        budget = dynamic_budget(self.policy, gains, third_canvas=True) if self.policy else 8
        selected = windows[:budget]
        local = pipeline.locals(pixels, self.checkpoint, selected)
        fusion = FUSIONS[1] if self.policy else FUSIONS[0]
        return fuse(fusion, base, local, selected, pixels.shape[:2], budget, config), len(selected), budget


def evaluate_dota_method(scenes, method, settings, config):
    dynamic = method.policy is not None
    pipeline = UnifiedPipeline(dict(settings, half=True, budget=12 if dynamic else 8,
                                    crop_side=640 if dynamic else settings["crop_side"]))
    elapsed, windows, predictions, peaks, budgets = [], [], [], [], Counter()
    for index, scene in enumerate(scenes):
        pixels = scene.pixels()
        if index == 0:
            pipeline.detector(method.checkpoint if method.imgsz is not None else ROUTE.scout,
                              method.imgsz if method.imgsz is not None else ROUTE.size)
            if method.imgsz is None:
                sniper = pipeline.detector(method.checkpoint, CANVAS_SIZE)
                warm_canvas = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), 114, dtype=np.uint8)
                sniper.raw(sniper.prepare(warm_canvas))
            method.predict(pipeline, pixels, config)
        pipeline.sync()
        torch.cuda.reset_peak_memory_stats(pipeline.device)
        start = perf_counter()
        rows, count, budget = method.predict(pipeline, pixels, config)
        pipeline.sync()
        elapsed.append((perf_counter() - start) * 1000)
        peaks.append(torch.cuda.max_memory_allocated(pipeline.device) / MIB)
        predictions.append(remap_vehicles(rows))
        windows.append(count)
        budgets[budget] += 1
        del pixels

    metrics = evaluate_vehicles(predictions, [scene.boxes for scene in scenes])
    return dict(status="ok", **metrics, mean_windows=float(np.mean(windows)), peak_vram_mib=max(peaks),
                median_latency_ms=float(np.median(elapsed)), p90_latency_ms=float(np.percentile(elapsed, 90)),
                **{f"frac_k{k}": budgets[k] / len(scenes) for k in (0, 4, 8, 12)})


def dota_report(stem, split, scenes, winner, settings, config, policies, protocol):
    manifest = [scene.manifest() for scene in scenes]
    for scene in manifest:
        print(f"{scene['scene']} {scene['width']}×{scene['height']}, {scene['vehicles']} vehicles, "
              f"{scene['tiny_vehicles']} tiny", flush=True)
    full_model = "Full" if "Full" in settings["weights"] else ROUTE.scout
    methods = [DotaMethod(f"Full-{size}", full_model, imgsz=size) for size in (1280, 2560, 4096)]
    methods.append(DotaMethod("Map-YOLO v1 (SniperNWD, Fixed K=8)", V1))
    methods.extend(DotaMethod(f"Map-YOLO v2 Unified (Dynamic_lam_{lam:.2f})", winner, policy=policies[lam])
                   for lam in LAMBDAS)
    rows = []
    for method in methods:
        print(f"DOTA {split} {method.name}", flush=True)
        try:
            result = evaluate_dota_method(scenes, method, settings, config)
        except torch.cuda.OutOfMemoryError as error:
            result = dict(status="cuda_oom", error=str(error))
        torch.cuda.empty_cache()
        rows.append(dict(split=split, images=len(scenes), method=method.name, checkpoint=method.checkpoint,
                         input_px=method.imgsz, crop_px=(None if method.imgsz else
                                                       640 if method.policy else settings["crop_side"]),
                         **(asdict(method.policy) if method.policy else {}), **result))
    publish(stem, rows, protocol=dict(protocol, scene_seed=SEED, stitched=len(scenes[0].sources) == 4,
                                      precision="fp16",
                                      stitch_sampling="seeded round-robin vehicle tiles, tiny-positive first, with background fill",
                                      third_canvas_rule="reuse tau_c2 on the gain sum for windows 9–12",
                                      tiny_hbb_max_area=TINY_AREA, tiny_recall_score=SCORE_THRESHOLD,
                                      timing_scope="preprocessing through fusion, with pixels already decoded/stitched",
                                      vram_scope="peak PyTorch CUDA allocation of the isolated method after warmup"),
            scenes=manifest)


def load_visdrone(split, cohort, args):
    if split == "official_val":
        gt = load_official_gt(cohort)
        path = DATA / "official_val.json"
        root = args.official_image_root
    else:
        path = TESTDEV_GT
        gt = _load_gt(path, 1610)
        _independent_testdev(gt, cohort)
        root = args.testdev_image_root
    if root is not None:
        gt["image_root"] = str(root.resolve(strict=True))
    return gt, dict(split=split, images=len(gt["images"]), annotations_sha256=sha256(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("visdrone_p1_compare", "visdrone_unified", "dota_4k8k_unified", "all"),
                        default="all")
    parser.add_argument("--p345-weights", type=Path, required=True)
    parser.add_argument("--p234-weights", type=Path, required=True)
    parser.add_argument("--full-weights", type=Path, help="Full-image DOTA weight override (default: frozen T0_640)")
    parser.add_argument("--device", default="cuda:0", help="CUDA device, e.g. 0 or cuda:0")
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    parser.add_argument("--dota-root", type=Path, default=DOTA_ROOT)
    args = parser.parse_args()

    weights = {model: str(path.resolve(strict=True)) for model, path in
               ((P345, args.p345_weights), (P234, args.p234_weights))}
    lock, digest, configs, cohort = _validate_freeze()
    frozen = lock["settings"]
    weights[V1] = frozen["weights"]["SniperNWD"]
    if args.full_weights is not None:
        weights["Full"] = str(args.full_weights.resolve(strict=True))
    device = f"cuda:{args.device}" if args.device.isdecimal() else args.device
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        parser.error("A CUDA device is required for the unified evaluation")
    settings = dict(frozen, device=device, weights=dict(frozen["weights"], **weights))
    initial = configs[ROUTE.name]
    tau_4 = initial.tau_by_budget[4]
    config = replace(initial, tau_by_budget={k: tau_4 for k in (0, 4, 8, 12)})
    compare = args.stage in ("visdrone_p1_compare", "all")
    vis_unified = args.stage in ("visdrone_unified", "all")
    dota = args.stage in ("dota_4k8k_unified", "all")
    policies = load_policies(FROZEN_POLICIES) if vis_unified or dota else {}
    protocol = dict(route_b_freeze_sha256=digest, refine=asdict(REFINE), fusion=asdict(config),
                    checkpoint_sha256={name: sha256(ROOT / settings["weights"][name])
                                       for name in (*weights, ROUTE.scout)},
                    gpu=torch.cuda.get_device_name(device), torch=torch.__version__)

    clean_gt, clean_audit = selection_cohort(frozen)
    clean = visdrone_quality(clean_gt, "clean_100", settings, config, (P345, P234), (FUSIONS[1],))
    if any(row["tiny_ap50_95"] is None or not isfinite(row["tiny_ap50_95"]) for row in clean):
        raise ValueError("P1 selection requires defined Tiny AP50:95 on clean_100")
    winner = max(clean, key=lambda row: row["tiny_ap50_95"])["checkpoint"]
    protocol.update(p1_winner=winner, p1_selection_split="clean_100")
    save_json(OUT / "p1_selection.json", dict(protocol=protocol, rows=clean, cohort=clean_audit))

    if compare or vis_unified:
        official_gt, official_source = load_visdrone("official_val", cohort, args)
        if compare:
            rows = visdrone_quality(official_gt, "official_val", settings, config, CHECKPOINTS, FUSIONS)
            publish("visdrone_p1_compare_results", rows, protocol=protocol, source=official_source)
            publish("visdrone_p1_forward_timing", paired_forward(settings), protocol=protocol)
    if vis_unified or dota:
        protocol.update(dynamic_policy_sha256=sha256(FROZEN_POLICIES),
                        dynamic_policies=[asdict(policies[lam]) for lam in LAMBDAS])
    if vis_unified:
        test_gt, test_source = load_visdrone("test-dev", cohort, args)
        rows = visdrone_quality(official_gt, "official_val", settings, config, (winner,), (), policies=policies)
        rows.extend(visdrone_quality(test_gt, "test-dev", settings, config, (winner,), (), policies=policies))
        publish("visdrone_unified_results", rows, protocol=protocol, sources=[official_source, test_source])
    if dota:
        scenes = stitch_dota(args.dota_root)
        dota_report("dota_4k8k_unified_results", "dota_4k8k", scenes, winner, settings, config, policies, protocol)
        native = [DotaScene(item.path.name, item.shape, ((item, 0, 0),), item.boxes)
                  for item in load_cohort(args.dota_root)]
        dota_report("dota_native_unified_results", "dota_native", native, winner, settings, config, policies, protocol)


if __name__ == "__main__":
    main()
