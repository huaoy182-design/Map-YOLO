"""Fine-tune the Stage 4 T0_640 checkpoint on native Sniper crops."""

from __future__ import annotations

import argparse
import math
import re
import time
from pathlib import Path

from stage4_common import ROOT, read_json, save_json, sha256


OUT = ROOT / "runs/route_b"
DEFAULT_INIT = ROOT / "runs/stage4/training/T0_640/weights/last.pt"


def _nwd_limit(value):
    if value.lower() == "none":
        return None
    return float(value)


def _verify_dataset(data):
    manifest_path = data.parent / "prepare_manifest.json"
    manifest = read_json(manifest_path)
    if (manifest["schema_version"], manifest["crop_side"], manifest["ignore_class"]) != (1, 320, 10):
        raise ValueError("Expected a Sniper crop dataset with 320 px crops and ignore class 10")
    if sha256(data) != manifest["dataset_yaml_sha256"]:
        raise ValueError(f"Dataset definition has changed since preparation: {data}")
    definition = read_json(data)
    if (Path(definition["path"]).resolve(), definition["train"], definition["val"]) != (
        data.parent, "images/train", "images/val",
    ):
        raise ValueError("Dataset paths must point to the verified crop folders")
    for fold in ("train", "val"):
        rows = manifest["crops"][fold]
        if len(rows) != manifest["counts"][fold]["crops"] or not rows:
            raise ValueError(f"Invalid crop count for {fold}")
        for field in ("image", "label"):
            folder = data.parent / f"{field}s" / fold
            hashes = {data.parent / row[field]: row[f"{field}_sha256"] for row in rows}
            if len(hashes) != len(rows) or set(folder.iterdir()) != set(hashes):
                raise ValueError(f"Crop files disagree with the preparation manifest: {folder}")
            for path, digest in hashes.items():
                if sha256(path) != digest:
                    raise ValueError(f"Crop file has changed since preparation: {path}")
    return manifest, sha256(manifest_path)


def train(args):
    if min(args.imgsz, args.epochs, args.batch) <= 0 or args.workers < 0 or args.close_mosaic < 0:
        raise ValueError("imgsz, epochs and batch must be positive, and workers and close_mosaic must be nonnegative")
    if not math.isfinite(args.lr0) or args.lr0 <= 0 or not 0 <= args.mosaic <= 1:
        raise ValueError("lr0 must be finite and positive and mosaic must be in [0, 1]")
    if args.device != "cpu" and not re.fullmatch(r"[0-9]+", args.device):
        raise ValueError("Use one CUDA device index or cpu")
    name = args.run_name or f"T0_640_sniper_{args.imgsz}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name) or name.endswith("."):
        raise ValueError("run_name must be a single directory name")
    folder = OUT / "sniper_training" / name
    if folder.exists():
        raise FileExistsError(folder)
    init = (ROOT / args.init).resolve(strict=True)
    data = (ROOT / args.data).resolve(strict=True)
    manifest, manifest_hash = _verify_dataset(data)

    import torch
    import ultralytics

    from map_yolo.sniper_nwd import SniperConfig, SniperTrainer

    recall = SniperConfig(
        use_ignore_regions=True, decouple_neg_denom=not args.couple_neg_denom,
        stride_relative=args.stride_relative, scale_mode=args.scale_mode, scale_threshold=args.scale_threshold,
        scale_small_weight=args.scale_small_weight, scale_sharpness=args.scale_sharpness,
        nwd_weight=args.nwd_weight, nwd_constant=args.nwd_constant, nwd_max_px=args.nwd_max_px,
    )
    settings = dict(
        imgsz=args.imgsz, epochs=args.epochs, batch=args.batch, lr0=args.lr0, optimizer="AdamW",
        device=args.device, workers=args.workers, mosaic=args.mosaic, close_mosaic=min(args.epochs, args.close_mosaic),
        seed=args.seed, deterministic=True, amp=True, patience=0, cache=False, plots=False, save=True,
        multi_scale=0.0, max_det=1000, nms=False, cls_pw=0.0,
    )
    init_hash = sha256(init)
    folder.mkdir(parents=True)
    started = time.perf_counter()
    trainer = SniperTrainer(cfg=recall, overrides=dict(settings, model=str(init), data=str(data),
                                                       project=str(folder.parent), name=name, exist_ok=True))
    trainer.train()
    checkpoint = folder / "weights/last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    save_json(folder / "training_manifest.json", dict(
        schema_version=1, run_name=name, ultralytics_args=dict(settings, imgsz=trainer.args.imgsz), recall=recall.as_dict(),
        environment=dict(torch=torch.__version__, ultralytics=ultralytics.__version__, cuda=torch.version.cuda,
                         device=str(trainer.device), gpu=torch.cuda.get_device_name(trainer.device)
                         if trainer.device.type == "cuda" else None),
        init=str(init), init_sha256=init_hash, dataset=str(data), dataset_yaml_sha256=manifest["dataset_yaml_sha256"],
        prepare_manifest_sha256=manifest_hash, crop_counts=manifest["counts"],
        held_out=manifest["source_splits"]["held_out"], checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint), elapsed_seconds=time.perf_counter() - started,
    ))
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name")
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--data", type=Path, default=OUT / "sniper_data/dataset.yaml")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nwd-weight", type=float, default=0.5)
    parser.add_argument("--nwd-constant", type=float, default=12.8)
    parser.add_argument("--nwd-max-px", type=_nwd_limit, default=32.0, help="sqrt(area) in input pixels, or none")
    parser.add_argument("--scale-mode", choices=("uniform", "hard_ignore", "step_weight", "sigmoid_weight"))
    parser.add_argument("--scale-threshold", type=float, default=12.0)
    parser.add_argument("--scale-small-weight", type=float, default=0.25)
    parser.add_argument("--scale-sharpness", type=float, default=4.0)
    parser.add_argument("--stride-relative", action="store_true", help="Reference scale threshold to a 480 px input")
    parser.add_argument("--couple-neg-denom", action="store_true", help="Use the legacy shared BCE denominator")
    print(train(parser.parse_args()))
