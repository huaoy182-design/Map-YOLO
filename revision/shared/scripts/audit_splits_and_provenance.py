"""Audit VisDrone splits, Stage-3/T0_640 initializer exposure, and native DOTA-v1.0 inventory."""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from map_yolo.visdrone import load_frames, scene_id, split_frames

OUT_DIR = ROOT / "revision/shared"
DOTA_ROOT = Path(r"E:\论文\DOTAv1\DOTAv1")
DOTA_VEHICLES = frozenset({9, 10})
TINY_AREA = 32.0 ** 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_frame_index(name: str) -> tuple[str, int | None]:
    stem = Path(name).stem
    parts = stem.split("_")
    sid = parts[0]
    try:
        return sid, int(parts[-1])
    except (ValueError, IndexError):
        return sid, None


def audit_visdrone_splits() -> dict:
    train_root = ROOT.parent / "VisDrone2019-DET-train"
    val_root = ROOT.parent / "VisDrone2019-DET-val"
    test_root = ROOT.parent / "VisDrone2019-DET-test-dev"

    train_frames = load_frames(train_root, "train")
    val_frames = load_frames(val_root, "val")
    splits = split_frames(train_frames, val_frames, seed=42)

    test_gt_path = ROOT / "data/visdrone/official_test_dev.json"
    test_gt = json.loads(test_gt_path.read_text(encoding="utf-8"))
    test_names = {im["file_name"] for im in test_gt["images"]}

    # Inspect actual Stage-3 and Stage-4 YOLO training folders on disk
    s3_train_dir = ROOT / "runs/stage3/data/visdrone/yolo/images/train"
    s3_val_dir = ROOT / "runs/stage3/data/visdrone/yolo/images/val"
    s4_train_dir = ROOT / "runs/stage4/data/yolo/images/train"
    s4_val_dir = ROOT / "runs/stage4/data/yolo/images/val"

    def dir_names(d: Path) -> set[str]:
        return {p.name for p in d.glob("*.jpg")} if d.is_dir() else set()

    sets = {
        "train_pool_4306": {f.image.name for f in splits["train_remainder"]},
        "train_pilot_1200": {f.image.name for f in splits["train_pilot"]},
        "train_monitor_80": {f.image.name for f in splits["train_monitor"]},
        "development_50": {f.image.name for f in splits["development"]},
        "parameters_50": {f.image.name for f in splits["parameters"]},
        "clean_100": {f.image.name for f in splits["development"]} | {f.image.name for f in splits["parameters"]},
        "official_overlap_train": {f.image.name for f in splits["official_overlap_train"]},
        "reserved_train": {f.image.name for f in splits["reserved_train"]},
        "official_val_548": {f.image.name for f in splits["official_val"]},
        "test_dev_1610": test_names,
        "disk_stage3_train": dir_names(s3_train_dir),
        "disk_stage3_val": dir_names(s3_val_dir),
        "disk_stage4_train": dir_names(s4_train_dir),
        "disk_stage4_val": dir_names(s4_val_dir),
    }

    split_summary = {}
    for k, names in sets.items():
        scenes = {scene_id(n) for n in names}
        split_summary[k] = {"images": len(names), "scenes": len(scenes)}

    # Pairwise intersections (image names and scene IDs)
    key_pairs = [
        ("train_pool_4306", "train_monitor_80"),
        ("train_pool_4306", "clean_100"),
        ("train_pool_4306", "official_val_548"),
        ("train_pool_4306", "test_dev_1610"),
        ("train_monitor_80", "clean_100"),
        ("train_monitor_80", "official_val_548"),
        ("train_monitor_80", "test_dev_1610"),
        ("clean_100", "official_val_548"),
        ("clean_100", "test_dev_1610"),
        ("official_val_548", "test_dev_1610"),
        ("disk_stage3_train", "train_pilot_1200"),
        ("disk_stage3_train", "official_val_548"),
        ("disk_stage3_val", "official_val_548"),
        ("disk_stage3_val", "train_monitor_80"),
        ("disk_stage3_val", "clean_100"),
        ("disk_stage4_train", "train_pool_4306"),
        ("disk_stage4_val", "train_monitor_80"),
        ("disk_stage4_val", "official_val_548"),
    ]
    intersections = {}
    for a, b in key_pairs:
        img_ov = sorted(sets[a] & sets[b])
        sc_a = {scene_id(n) for n in sets[a]}
        sc_b = {scene_id(n) for n in sets[b]}
        sc_ov = sorted(sc_a & sc_b)
        intersections[f"{a}__vs__{b}"] = {
            "image_overlap": len(img_ov),
            "scene_overlap": len(sc_ov),
            "sample_scenes": sc_ov[:10],
        }

    # Check exact file-byte duplicates (MD5) across train, val, and test-dev!
    name_to_path = {}
    for f in train_frames:
        name_to_path[("train", f.image.name)] = f.image
    for f in val_frames:
        name_to_path[("val", f.image.name)] = f.image
    test_img_root = Path(test_gt["image_root"])
    for im in test_gt["images"]:
        p = test_img_root / im["file_name"]
        if p.is_file():
            name_to_path[("test_dev", im["file_name"])] = p

    md5_map = defaultdict(list)
    for (sp, name), path in name_to_path.items():
        h = hashlib.md5(path.read_bytes()).hexdigest()
        md5_map[h].append(f"{sp}:{name}")
    cross_split_byte_dups = []
    within_split_byte_dups = []
    for h, items in md5_map.items():
        if len(items) > 1:
            sps = {it.split(":")[0] for it in items}
            if len(sps) > 1:
                cross_split_byte_dups.append({"md5": h, "items": items})
            else:
                within_split_byte_dups.append({"md5": h, "items": items})

    # Check Stage-3/Stage-4 initializer lineage
    s3_meta = json.loads((ROOT / "runs/stage3/training/20261127-112012-937441/stage3_training.json").read_text(encoding="utf-8"))
    s4_meta = json.loads((ROOT / "runs/stage4/training/T0_640/stage4_training.json").read_text(encoding="utf-8"))
    t0_1280_meta = json.loads((ROOT / "runs/route_b/baselines/T0_1280/training_manifest.json").read_text(encoding="utf-8"))
    ds_rank_ckpt = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/last.pt"
    ds_rank_best = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/best.pt"
    ds_bin_ckpt = ROOT / "runs/v3_dual_scale/dual_scale_e25_s42/last.pt"

    # Also check Stage-2 / parameter-split (220 images) used in step1_ctcf!
    param220_path = ROOT / "runs/multiresolution/parameter-split.json"
    param220_overlap = {}
    if param220_path.is_file():
        p220 = json.loads(param220_path.read_text(encoding="utf-8"))
        p220_names = {im["file_name"] for im in p220["images"]}
        p220_scenes = {scene_id(n) for n in p220_names}
        for k in ("train_pool_4306", "train_monitor_80", "clean_100", "official_val_548", "test_dev_1610", "reserved_train"):
            param220_overlap[k] = {
                "image_overlap": len(p220_names & sets[k]),
                "scene_overlap": len(p220_scenes & {scene_id(n) for n in sets[k]}),
            }
        split_summary["multires_parameters_220"] = {"images": len(p220_names), "scenes": len(p220_scenes)}

    weights_hashes = {
        "weights/yolo26n.pt": sha256_file(ROOT / "weights/yolo26n.pt"),
        "stage3_init_last.pt": sha256_file(ROOT / "runs/stage3/training/20261127-112012-937441/weights/last.pt"),
        "T0_640_last.pt": sha256_file(ROOT / "runs/stage4/training/T0_640/weights/last.pt"),
        "T0_1280_last.pt": sha256_file(ROOT / "runs/route_b/baselines/T0_1280/weights/last.pt"),
        "DS_rank_e35_last.pt": sha256_file(ds_rank_ckpt),
        "DS_rank_e35_best.pt": sha256_file(ds_rank_best),
        "DS_bin_e25_last.pt": sha256_file(ds_bin_ckpt),
    }

    return {
        "splits": split_summary,
        "intersections": intersections,
        "multires_parameters_220_overlap": param220_overlap,
        "cross_split_byte_duplicates": cross_split_byte_dups,
        "within_split_byte_duplicates_count": len(within_split_byte_dups),
        "initializer_lineage": {
            "stage3_epochs": s3_meta["config"]["epochs"],
            "stage3_train_images": len(sets["disk_stage3_train"]),
            "stage3_val_images": len(sets["disk_stage3_val"]),
            "stage3_val_equals_official_val": sets["disk_stage3_val"] == sets["official_val_548"],
            "stage3_val_equals_train_monitor": sets["disk_stage3_val"] == sets["train_monitor_80"],
            "stage4_T0_640_epochs": s4_meta["config"]["train"]["epochs"],
            "stage4_train_images": len(sets["disk_stage4_train"]),
            "stage4_val_images": len(sets["disk_stage4_val"]),
            "stage4_val_equals_train_monitor": sets["disk_stage4_val"] == sets["train_monitor_80"],
            "T0_1280_epochs": t0_1280_meta["ultralytics_args"]["epochs"],
            "T0_1280_batch": t0_1280_meta["ultralytics_args"]["batch"],
            "T0_1280_elapsed_seconds": t0_1280_meta["elapsed_seconds"],
            "weights_sha256": weights_hashes,
        },
    }


def obb_to_hbb(line: str, width: int, height: int):
    fields = line.split()
    if not fields:
        return None
    cls_id = int(fields[0])
    coords = tuple(map(float, fields[1:]))
    xs, ys = coords[::2], coords[1::2]
    x1 = max(0.0, min(width, min(xs) * width))
    y1 = max(0.0, min(height, min(ys) * height))
    x2 = max(0.0, min(width, max(xs) * width))
    y2 = max(0.0, min(height, max(ys) * height))
    if x1 >= x2 or y1 >= y2:
        return None
    return cls_id, (x1, y1, x2, y2), (x2 - x1) * (y2 - y1)


def audit_dota_native() -> dict:
    # Load stitched mosaic source manifest to check overlap!
    stitched_path = ROOT / "runs/v2_research/route1_6k8k_upgrade/dota_6k8k_route1_cudagraph.json"
    stitched_sources = set()
    if stitched_path.is_file():
        stitched_data = json.loads(stitched_path.read_text(encoding="utf-8"))
        for sc in stitched_data.get("scenes", []):
            for src in sc.get("sources", []):
                stitched_sources.add(src["file"])

    hist57_path = ROOT / "runs/route_b/cross_dataset_dota/dota_2k4k_summary.json"
    hist57_names = set()
    if hist57_path.is_file():
        hist57_names = set(json.loads(hist57_path.read_text(encoding="utf-8")).get("images", []))

    rows = []
    bucket_stats = defaultdict(lambda: {"images": 0, "with_vehicles": 0, "empty_vehicles": 0, "vehicles": 0, "tiny_vehicles": 0})
    for path in sorted((DOTA_ROOT / "images/val").iterdir()):
        if path.suffix.lower() not in {".jpg", ".png"}:
            continue
        with Image.open(path) as im:
            w, h = im.size
        label = DOTA_ROOT / "labels/val" / f"{path.stem}.txt"
        all_objs = 0
        vehicles = 0
        tiny_vehicles = 0
        if label.is_file():
            for line in label.read_text(encoding="utf-8").splitlines():
                parsed = obb_to_hbb(line, w, h)
                if parsed is None:
                    continue
                cls_id, _, area = parsed
                all_objs += 1
                if cls_id in DOTA_VEHICLES:
                    vehicles += 1
                    if area <= TINY_AREA:
                        tiny_vehicles += 1
        max_side = max(w, h)
        if max_side < 1024:
            bucket = "<1024"
        elif max_side < 2048:
            bucket = "1024-2047"
        elif max_side < 4096:
            bucket = "2048-4095"
        elif max_side < 6000:
            bucket = "4096-5999"
        else:
            bucket = ">=6000"

        bs = bucket_stats[bucket]
        bs["images"] += 1
        bs["with_vehicles"] += int(vehicles > 0)
        bs["empty_vehicles"] += int(vehicles == 0)
        bs["vehicles"] += vehicles
        bs["tiny_vehicles"] += tiny_vehicles

        rows.append({
            "file_name": path.name,
            "width": w,
            "height": h,
            "max_side": max_side,
            "megapixels": round(w * h / 1e6, 3),
            "bucket": bucket,
            "all_objects": all_objs,
            "vehicles": vehicles,
            "tiny_vehicles": tiny_vehicles,
            "in_hist57": path.name in hist57_names,
            "in_stitched48": path.name in stitched_sources,
        })

    csv_path = OUT_DIR / "native_dota_manifest.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    ge4000 = [r for r in rows if r["max_side"] >= 4000]
    ge4000_veh = [r for r in ge4000 if r["vehicles"] > 0]
    ge6000 = [r for r in rows if r["max_side"] >= 6000]
    ge6000_veh = [r for r in ge6000 if r["vehicles"] > 0]
    ge2048 = [r for r in rows if r["max_side"] >= 2048]
    ge2048_veh = [r for r in ge2048 if r["vehicles"] > 0]

    return {
        "total_images": len(rows),
        "total_with_vehicles": sum(1 for r in rows if r["vehicles"] > 0),
        "total_empty_vehicles": sum(1 for r in rows if r["vehicles"] == 0),
        "total_vehicles": sum(r["vehicles"] for r in rows),
        "total_tiny_vehicles": sum(r["tiny_vehicles"] for r in rows),
        "hist57_count": len(hist57_names),
        "stitched48_count": len(stitched_sources),
        "overlap_hist57_and_stitched48": len(hist57_names & stitched_sources),
        "buckets": dict(bucket_stats),
        "native_ge2048_all": {"images": len(ge2048), "with_vehicles": len(ge2048_veh), "vehicles": sum(r["vehicles"] for r in ge2048), "tiny_vehicles": sum(r["tiny_vehicles"] for r in ge2048)},
        "native_ge4000_all": {"images": len(ge4000), "with_vehicles": len(ge4000_veh), "vehicles": sum(r["vehicles"] for r in ge4000), "tiny_vehicles": sum(r["tiny_vehicles"] for r in ge4000)},
        "native_ge6000_all": {"images": len(ge6000), "with_vehicles": len(ge6000_veh), "vehicles": sum(r["vehicles"] for r in ge6000), "tiny_vehicles": sum(r["tiny_vehicles"] for r in ge6000)},
        "manifest_csv": str(csv_path.relative_to(ROOT)),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report = {
        "visdrone": audit_visdrone_splits(),
        "dota_native_val": audit_dota_native(),
    }
    out_path = OUT_DIR / "data_and_split_audit.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
