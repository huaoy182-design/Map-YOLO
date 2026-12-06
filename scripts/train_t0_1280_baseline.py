"""Train the resolution-matched T0_1280 full-image strong baseline on the frozen Stage-4 train_pool."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from stage4_common import ROOT, read_json, save_json, sha256


DEFAULT_INIT = ROOT / "runs/stage4/training/T0_640/weights/last.pt"
DEFAULT_DATA = ROOT / "runs/stage4/data/yolo/dataset.yaml"
OUT = ROOT / "runs/route_b/baselines"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="T0_1280")
    parser.add_argument("--init", type=Path, default=DEFAULT_INIT)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--lr0", type=float, default=0.0005)
    parser.add_argument("--close-mosaic", type=int, default=5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    folder = OUT / args.name
    if (folder / "training_manifest.json").exists():
        print(f"Already completed: {folder}", flush=True)
        return

    import torch
    import ultralytics
    from map_yolo.stage1_train import RecallConfig, RecallTrainer

    init = args.init.resolve(strict=True)
    data = args.data.resolve(strict=True)
    s4_meta = read_json(ROOT / "runs/stage4/training/T0_640/stage4_training.json")
    if sha256(init) != s4_meta["checkpoint_sha256"]:
        raise ValueError("Initializer does not match frozen T0_640 sha256")
    if sha256(data) != s4_meta["data_sha256"]:
        raise ValueError("Dataset yaml does not match frozen Stage-4 train_pool sha256")

    train_args = dict(
        epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, workers=args.workers,
        device=0, seed=args.seed, optimizer="AdamW", lr0=args.lr0, amp=True,
        deterministic=True, patience=0, plots=False, cache=False,
        close_mosaic=args.close_mosaic, multi_scale=0.0, max_det=1000,
    )
    recall = RecallConfig()
    RecallTrainer.recall_cfg = recall
    RecallTrainer.model_builder = None

    folder.mkdir(parents=True, exist_ok=True)
    overrides = dict(model=str(init), data=str(data), project=str(folder.parent),
                     name=args.name, exist_ok=True, **train_args)
    t0 = time.perf_counter()
    trainer = RecallTrainer(overrides=overrides)
    trainer.train()
    ckpt = folder / "weights/last.pt"
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    save_json(folder / "training_manifest.json", dict(
        schema_version=1,
        name=args.name,
        note="Resolution-matched 1280 full-image strong baseline: initialized from frozen T0_640 and adapted for 15 epochs (lr0=5e-4, close_mosaic=5, matching Sniper-NWD adaptation budget) on exact frozen Stage-4 train_pool (4,306 scene-disjoint images).",
        ultralytics_args=train_args,
        recall=recall.as_dict(),
        environment=dict(torch=torch.__version__, ultralytics=ultralytics.__version__,
                         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)),
        init=str(init),
        init_sha256=sha256(init),
        data=str(data),
        data_sha256=sha256(data),
        checkpoint=str(ckpt),
        checkpoint_sha256=sha256(ckpt),
        elapsed_seconds=time.perf_counter() - t0,
    ))
    print(f"Completed T0_1280: {ckpt}", flush=True)


if __name__ == "__main__":
    main()
