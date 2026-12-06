"""Train Map-YOLO v2 Priority 1 crop specialists (P345+NWD-TAL and P234+NWD-TAL)."""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stage4_common import read_json, save_json, sha256
from train_route_b_sniper import DEFAULT_INIT, OUT as ROUTE_B_OUT, _verify_dataset

V2_OUT = ROOT / "runs/v2_research/p1_sniper_p2"
P234_YAML = ROOT / "configs/v2_research/yolo26n_p234.yaml"


def _copy_training_data(source, manifest, destination):
    """Keep Ultralytics' generated caches with the v2 run."""
    for fold in ("train", "val"):
        for field in ("image", "label"):
            (destination / f"{field}s" / fold).mkdir(parents=True)
        for row in manifest["crops"][fold]:
            for field in ("image", "label"):
                relative = row[field]
                copied = destination / relative
                copyfile(source.parent / relative, copied)
                if sha256(copied) != row[f"{field}_sha256"]:
                    raise ValueError(f"Dataset file changed during copy: {relative}")
    definition = read_json(source)
    definition["path"] = destination.as_posix()
    dataset = destination / "dataset.yaml"
    save_json(dataset, definition)
    return dataset


def train_variant(args):
    variant = args.variant
    run_name = args.run_name or f"Sniper_{variant}_e{args.epochs}_s{args.seed}"
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name) or run_name.endswith("."):
        raise ValueError("run_name must be a single directory name")
    folder = V2_OUT / run_name
    if folder.exists():
        raise FileExistsError(f"Output directory already exists: {folder}")

    init = (ROOT / args.init).resolve(strict=True)
    data = (ROOT / args.data).resolve(strict=True)
    manifest, manifest_hash = _verify_dataset(data)

    import torch
    import ultralytics
    from map_yolo.sniper_v2_p2 import SniperV2Config, SniperV2Trainer

    cfg = SniperV2Config(
        use_ignore_regions=True,
        decouple_neg_denom=True,
        nwd_weight=args.nwd_weight,
        nwd_constant=args.nwd_constant,
        nwd_max_px=args.nwd_max_px,
        tal_nwd_weight=args.tal_nwd_weight,
        tal_nwd_max_px=args.tal_nwd_max_px,
        decouple_tal_quality=args.decouple_tal_quality,
    )
    settings = dict(
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        lr0=args.lr0,
        optimizer="AdamW",
        device=args.device,
        workers=args.workers,
        mosaic=args.mosaic,
        close_mosaic=min(args.epochs, args.close_mosaic),
        seed=args.seed,
        deterministic=True,
        amp=True,
        patience=0,
        cache=False,
        plots=False,
        save=True,
        multi_scale=0.0,
        max_det=1000,
        nms=False,
        cls_pw=0.0,
    )
    init_hash = sha256(init)
    folder.mkdir(parents=True)
    training_data = _copy_training_data(data, manifest, folder / "dataset")
    started = time.perf_counter()

    if variant == "p345_nwdtal":
        model_arg = str(init)
        transfer_init = None
    elif variant == "p234_nwdtal":
        model_arg = str(P234_YAML)
        transfer_init = init
    else:
        raise ValueError(f"Unknown variant: {variant}")

    trainer = SniperV2Trainer(
        cfg=cfg,
        transfer_init=transfer_init,
        overrides=dict(settings, model=model_arg, data=str(training_data),
                       project=str(V2_OUT), name=run_name, exist_ok=True),
    )
    trainer.train()
    checkpoint = folder / "weights/last.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    save_json(folder / "training_manifest.json", dict(
        schema_version=1,
        variant=variant,
        run_name=run_name,
        ultralytics_args=dict(settings, imgsz=trainer.args.imgsz),
        recall=cfg.as_dict(),
        transfer_stats=trainer.transfer_stats,
        environment=dict(
            torch=torch.__version__,
            ultralytics=ultralytics.__version__,
            cuda=torch.version.cuda,
            device=str(trainer.device),
            gpu=torch.cuda.get_device_name(trainer.device) if trainer.device.type == "cuda" else None,
        ),
        init=str(init),
        init_sha256=init_hash,
        dataset=str(data),
        dataset_yaml_sha256=manifest["dataset_yaml_sha256"],
        run_dataset=str(training_data),
        run_dataset_yaml_sha256=sha256(training_data),
        prepare_manifest_sha256=manifest_hash,
        checkpoint=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        elapsed_seconds=time.perf_counter() - started,
    ))
    print(f"Finished {run_name} -> {checkpoint}")
    return checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("p345_nwdtal", "p234_nwdtal"), required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--data", type=Path, default=ROUTE_B_OUT / "sniper_data/dataset.yaml")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mosaic", type=float, default=0.5)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--nwd-weight", type=float, default=0.5)
    parser.add_argument("--nwd-constant", type=float, default=12.8)
    parser.add_argument("--nwd-max-px", type=float, default=32.0)
    parser.add_argument("--tal-nwd-weight", type=float, default=0.5)
    parser.add_argument("--tal-nwd-max-px", type=float, default=32.0)
    parser.add_argument("--decouple-tal-quality", action=argparse.BooleanOptionalAction, default=True,
                        help="Use NWD for tiny-target ranking and pure CIoU for target quality.")
    train_variant(parser.parse_args())
