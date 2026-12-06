"""Export native 320 px VisDrone crops from scene-disjoint training and monitor pools."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from stage4_common import DATA, ROOT, imread, save_json, sha256

from map_yolo.multires_sampling import make_response
from map_yolo.visdrone import CLASS_NAMES, effective_scales, scene_id


OUT = ROOT / "runs/route_b"
CROP_SIDE = 320
JITTER = 96
TINY_REF_PX = 16.0
IGNORE_CLASS = len(CLASS_NAMES)
HELD_OUT = {"development": 50, "parameters": 50, "multires_220": 220, "official_val": 548}
ANNOTATION_KEYS = ("annotations", "ignored_regions", "ignored_annotations", "other_annotations")


@dataclass(frozen=True, slots=True)
class ObjectBox:
    xywh: tuple[float, float, float, float]
    class_id: int
    original_area: float


@dataclass(frozen=True, slots=True)
class SourceImage:
    path: Path
    width: int
    height: int
    scene: str
    boxes: tuple[ObjectBox, ...]


@dataclass(frozen=True, slots=True)
class Crop:
    source: SourceImage
    window: tuple[int, int, int, int]
    residual_mean: float | None = None


def assert_scene_disjoint(**groups):
    """Raise even under python -O if any effective split shares a sequence."""
    for (a_name, a), (b_name, b) in combinations(groups.items(), 2):
        overlap = a & b
        if overlap:
            raise ValueError(f"Scene leakage between {a_name} and {b_name}: {', '.join(sorted(overlap))}")


def _image_names(records):
    names = set()
    for row in records:
        name = row["file_name"]
        if Path(name).name != name or row["scene_id"] != scene_id(name) or name in names:
            raise ValueError(f"Invalid or duplicate split image record: {row}")
        names.add(name)
    return names


def _check_stage3_membership(name, names, splits):
    entry = splits[name]
    if set(entry["files"]) != names or set(entry["groups"]) != {scene_id(n) for n in names}:
        raise ValueError(f"{name} COCO membership disagrees with splits.json")


def load_sources():
    """Read frozen split metadata and use only stage4 pool and monitor annotations for crops."""
    paths = {"splits": DATA / "splits.json", "train_pool": ROOT / "runs/stage4/data/train_pool.json",
             "multires_220": ROOT / "runs/multiresolution/parameter-split.json",
             **{name: DATA / f"{name}.json" for name in ("development", "parameters", "official_val", "train_monitor")}}
    inputs = {}

    def read(name):
        path = paths[name]
        payload = path.read_bytes()
        inputs[name] = {"path": path.relative_to(ROOT).as_posix(), "sha256": hashlib.sha256(payload).hexdigest()}
        return json.loads(payload)

    splits = read("splits")["splits"]
    held_names = {}
    for name, expected in HELD_OUT.items():
        names = _image_names(read(name)["images"])
        if len(names) != expected:
            raise ValueError(f"{name} has {len(names)} images, expected {expected}")
        if name == "multires_220":
            if not names <= set(splits["reserved_train"]["files"]):
                raise ValueError("Multiresolution parameters must belong to reserved_train")
        else:
            _check_stage3_membership(name, names, splits)
        held_names[name] = names

    pool = read("train_pool")
    monitor = read("train_monitor")
    pool_names = _image_names(pool["images"])
    monitor_names = _image_names(monitor["images"])
    _check_stage3_membership("train_remainder", pool_names, splits)
    _check_stage3_membership("train_monitor", monitor_names, splits)

    held_groups = {name: {scene_id(n) for n in names} for name, names in held_names.items()}
    excluded_names = set().union(*held_names.values())
    excluded_scenes = set().union(*held_groups.values())
    monitor_scenes = {scene_id(n) for n in monitor_names}
    pool_scenes = {scene_id(n) for n in pool_names}
    train_excluded_scenes = excluded_scenes | monitor_scenes
    train_names = {n for n in pool_names - excluded_names if scene_id(n) not in train_excluded_scenes}
    val_names = {n for n in monitor_names - excluded_names if scene_id(n) not in excluded_scenes}
    assert_scene_disjoint(train={scene_id(n) for n in train_names},
                          val={scene_id(n) for n in val_names}, held_out=excluded_scenes)

    audit = {
        "inputs": inputs,
        "held_out": {name: {"images": len(names), "scene_ids": sorted(held_groups[name]),
                            "stage4_pool_image_overlap": len(pool_names & names),
                            "stage4_pool_scene_overlap": sorted(pool_scenes & held_groups[name])}
                     for name, names in held_names.items()},
        "held_out_pairwise_scene_overlap": {f"{a}/{b}": sorted(held_groups[a] & held_groups[b])
                                            for a, b in combinations(held_groups, 2)},
        "excluded_pool_images": len(pool_names - train_names),
        "excluded_monitor_images": len(monitor_names - val_names),
    }
    return _source_images(pool, train_names), _source_images(monitor, val_names), excluded_scenes, audit


def _source_images(data, allowed):
    image_root = Path(data["image_root"])
    lookup = {row["id"]: row for row in data["images"]}
    if len(lookup) != len(data["images"]):
        raise ValueError("Duplicate source image IDs")
    boxes = defaultdict(list)
    for key in ANNOTATION_KEYS:
        for row in data[key]:
            image_id = row["image_id"]
            if lookup[image_id]["file_name"] not in allowed:
                continue
            bbox = row["bbox"]
            if bbox is None or bbox[2] <= 0 or bbox[3] <= 0:
                continue
            category = row["category_id"]
            positive = key == "annotations" and row["score"] == 1 and 1 <= category <= IGNORE_CLASS
            _, _, width, height = row.get("raw_bbox", bbox)
            boxes[image_id].append(ObjectBox(tuple(bbox), category - 1 if positive else IGNORE_CLASS,
                                             width * height))
    return [SourceImage(image_root / row["file_name"], row["width"], row["height"], row["scene_id"], tuple(boxes[i]))
            for i, row in sorted(lookup.items(), key=lambda item: item[1]["file_name"])
            if row["file_name"] in allowed and min(row["width"], row["height"]) >= CROP_SIDE]


def crop_label(box, window):
    """Return a class and crop-local xywh for a positive-area intersection."""
    x, y, w, h = box.xywh
    x1, y1, x2, y2 = window
    left, top = max(x, x1), max(y, y1)
    width, height = min(x + w, x2) - left, min(y + h, y2) - top
    if width <= 0 or height <= 0:
        return None
    keep = width * height >= 0.5 * box.original_area and min(width, height) >= 2
    return (box.class_id if keep else IGNORE_CLASS), (left - x1, top - y1, width, height)


def crop_labels(boxes, window):
    return [label for box in boxes if (label := crop_label(box, window)) is not None]


def _positive_crops(sources, count, rng):
    if not count:
        return []
    candidates = []
    for source in sources:
        sx, sy = effective_scales(source.width, source.height, 640)
        targets = [box for box in source.boxes if box.class_id != IGNORE_CLASS and min(box.xywh[2:]) >= 2
                   and 0.5 * box.original_area <= box.xywh[2] * box.xywh[3] < TINY_REF_PX**2 / (sx * sy)]
        if targets:
            candidates.append((source, targets))
    if not candidates:
        raise ValueError("No eligible 640-reference tiny targets for positive crops")

    seen = set()
    result = []
    for _ in range(count * 50):
        source, targets = rng.choice(candidates)
        target = rng.choice(targets)
        x, y, w, h = target.xywh
        left = min(source.width - CROP_SIDE, max(0, round(x + w / 2 - CROP_SIDE / 2) + rng.randint(-JITTER, JITTER)))
        top = min(source.height - CROP_SIDE, max(0, round(y + h / 2 - CROP_SIDE / 2) + rng.randint(-JITTER, JITTER)))
        window = (left, top, left + CROP_SIDE, top + CROP_SIDE)
        key = (source.path, window)
        label = crop_label(target, window)
        if key not in seen and label is not None and label[0] != IGNORE_CLASS:
            result.append(Crop(source, window))
            seen.add(key)
            if len(result) == count:
                return result
    raise ValueError(f"Found {len(result)} unique positive crops, requested {count}")


def _grid_origins(length, step):
    last = length - CROP_SIDE
    return np.array([*range(0, last, step), last], dtype=np.intp)


def empty_windows(source, step):
    """Enumerate native grid windows with strictly zero overlap with any annotation."""
    if min(source.width, source.height) < CROP_SIDE:
        return []
    xs = _grid_origins(source.width, step)
    ys = _grid_origins(source.height, step)
    votes = np.zeros((len(ys) + 1, len(xs) + 1), dtype=np.int32)
    if source.boxes:
        x, y, w, h = np.asarray([box.xywh for box in source.boxes]).T
        left = np.searchsorted(xs, x - CROP_SIDE, side="right")
        right = np.searchsorted(xs, x + w, side="left")
        top = np.searchsorted(ys, y - CROP_SIDE, side="right")
        bottom = np.searchsorted(ys, y + h, side="left")
        np.add.at(votes, (top, left), 1)
        np.add.at(votes, (top, right), -1)
        np.add.at(votes, (bottom, left), -1)
        np.add.at(votes, (bottom, right), 1)
    row, col = np.nonzero(votes.cumsum(0).cumsum(1)[:-1, :-1] == 0)
    return [(int(x), int(y), int(x) + CROP_SIDE, int(y) + CROP_SIDE) for x, y in zip(xs[col], ys[row])]


def _load_pixels(source):
    image = imread(source.path)
    if image is None or image.shape[:2] != (source.height, source.width):
        raise ValueError(f"Image is unreadable or disagrees with split geometry: {source.path}")
    return image


def _residual_crops(sources, step):
    for source in sources:
        windows = empty_windows(source, step)
        if not windows:
            continue
        response, _ = make_response(_load_pixels(source), method="average", longest=640)
        height, width = response.shape
        integral = cv2.integral(response, sdepth=cv2.CV_64F)
        for window in windows:
            x1, y1, x2, y2 = window
            left, top = x1 * width // source.width, y1 * height // source.height
            right = math.ceil(x2 * width / source.width)
            bottom = math.ceil(y2 * height / source.height)
            total = integral[bottom, right] - integral[top, right] - integral[bottom, left] + integral[top, left]
            mean = float(total) / ((right - left) * (bottom - top))
            yield Crop(source, window, mean)


def _sample_crops(sources, count, negative_fraction, step, rng):
    nneg = round(count * negative_fraction)
    positives = _positive_crops(sources, count - nneg, rng)
    negatives = heapq.nsmallest(nneg, _residual_crops(sources, step),
                               key=lambda crop: (-crop.residual_mean, crop.source.path.name, crop.window))
    if len(negatives) != nneg:
        raise ValueError(f"Found {len(negatives)} empty grid windows, requested {nneg}. Use a smaller --negative-step.")
    return positives + negatives


def _write_fold(build, fold, crops):
    images = build / "images" / fold
    labels = build / "labels" / fold
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    records = []
    by_source = defaultdict(list)
    for crop in crops:
        by_source[crop.source.path].append(crop)
    for batch in by_source.values():
        source = batch[0].source
        image = _load_pixels(source)
        for crop in batch:
            x1, y1, x2, y2 = crop.window
            name = f"{source.path.stem}__x{x1:04d}_y{y1:04d}"
            crop_image, crop_txt = images / f"{name}.png", labels / f"{name}.txt"
            rows = crop_labels(source.boxes, crop.window)
            negative = crop.residual_mean is not None
            if negative and rows:
                raise ValueError(f"Hard-negative crop intersects an annotation: {name}")
            lines = []
            for cls, (x, y, w, h) in rows:
                normalized = ((x + w / 2) / CROP_SIDE, (y + h / 2) / CROP_SIDE, w / CROP_SIDE, h / CROP_SIDE)
                lines.append(f"{cls} " + " ".join(f"{v:.9f}" for v in normalized) + "\n")
            success, buf = cv2.imencode(".png", image[y1:y2, x1:x2], [cv2.IMWRITE_PNG_COMPRESSION, 3])
            if not success:
                raise OSError(f"Failed to encode {crop_image}")
            crop_image.write_bytes(buf.tobytes())
            crop_txt.write_bytes("".join(lines).encode("utf-8"))
            nignore = sum(cls == IGNORE_CLASS for cls, _ in rows)
            records.append(dict(source=source.path.name, scene_id=source.scene, window_xyxy=crop.window,
                                residual_mean=crop.residual_mean, positives=len(rows) - nignore, ignores=nignore,
                                image=crop_image.relative_to(build).as_posix(), image_sha256=sha256(crop_image),
                                label=crop_txt.relative_to(build).as_posix(), label_sha256=sha256(crop_txt)))
    return sorted(records, key=lambda row: row["image"])


def _counts(records):
    types = Counter("hard_negative_crops" if row["residual_mean"] is not None else "positive_crops" for row in records)
    return dict(crops=len(records), source_images=len({row["source"] for row in records}),
                scene_ids=sorted({row["scene_id"] for row in records}), positive_crops=types["positive_crops"],
                hard_negative_crops=types["hard_negative_crops"], positives=sum(row["positives"] for row in records),
                ignores=sum(row["ignores"] for row in records))


def prepare(args):
    output = (ROOT / args.output).resolve()
    if OUT.resolve() not in output.parents:
        raise ValueError("Sniper dataset output must be a child of runs/route_b")
    if output.exists():
        raise FileExistsError(output)
    if min(args.train_crops, args.val_crops, args.negative_step) < 1 or not 0 <= args.negative_fraction < 1:
        raise ValueError("Crop counts and negative step must be positive and negative fraction must be in [0, 1)")
    if any(round(count * args.negative_fraction) == count for count in (args.train_crops, args.val_crops)):
        raise ValueError("Each split must contain at least one positive crop")

    train, val, held_out, audit = load_sources()
    crops = {
        "train": _sample_crops(train, args.train_crops, args.negative_fraction, args.negative_step,
                               random.Random(args.seed)),
        "val": _sample_crops(val, args.val_crops, args.negative_fraction, args.negative_step,
                             random.Random(args.seed + 1)),
    }
    assert_scene_disjoint(held_out=held_out, **{fold: {c.source.scene for c in items} for fold, items in crops.items()})

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="sniper-", dir=output.parent) as temporary:
        build = Path(temporary) / "data"
        records = {fold: _write_fold(build, fold, items) for fold, items in crops.items()}
        dataset = build / "dataset.yaml"
        save_json(dataset, dict(path=output.as_posix(), train="images/train", val="images/val", names=list(CLASS_NAMES)))
        counts = {fold: _counts(items) for fold, items in records.items()}
        save_json(build / "prepare_manifest.json", dict(
            schema_version=1, crop_side=CROP_SIDE, tiny_640_ref_px=TINY_REF_PX, jitter_px=JITTER,
            seed=args.seed, val_seed=args.seed + 1, negative_step=args.negative_step,
            negative_fraction=args.negative_fraction, ignore_class=IGNORE_CLASS, counts=counts,
            dataset_yaml_sha256=sha256(dataset), source_splits=audit, crops=records,
        ))
        build.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT / "sniper_data")
    parser.add_argument("--train-crops", type=int, default=3200)
    parser.add_argument("--val-crops", type=int, default=300)
    parser.add_argument("--negative-fraction", type=float, default=0.25)
    parser.add_argument("--negative-step", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    print(json.dumps(prepare(parser.parse_args()), indent=2))
