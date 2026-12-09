"""Single-factor controlled DualScale trainer (Section 3.2 & 3.4) isolated under revision/DS/runs/.

Supports:
- Multi-seed runs (--seed 42, 43, 44) under unified 35-epoch close_mosaic=7 recipe
- Gate loss single-factor ablation: --gate-loss-mode binary | count_bce | density_rank
- Spatial disjointness single-factor ablation: --no-disjoint (sets drop_global_p4=False during both train & eval)
- Exact resumability (--resume) without modifying any original scripts/ or runs/ directories.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from itertools import islice
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / "revision/shared/runtime"))

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler
from ultralytics.utils.torch_utils import ModelEMA

from map_yolo.dual_scale_sparse import (
    GLOBAL_P4_ANCHORS,
    HALO_PX,
    INPUT_SHAPE,
    TILE_PX,
    DualScaleSparseDetector,
)
from map_yolo.dual_scale_sparse_train import (
    GATE_SMALL_SIDE_PX,
    NWD_MAX_SIDE_PX,
    UnifiedDualScaleLoss,
    gate_targets_256,
)
from map_yolo.fovea_p2_train import FLIP_P, HSV_GAINS, TRANSLATE, Stage4FoveaDataset
from train_route3_dual_scale import DUAL_MOSAIC_P, DUAL_SCALE_LIMITS, LOSS_NAMES, DualScaleDataset, optimizer_groups
from train_route3_fovea_p2 import BASELINE, DATASET, T0_640, checkpoint, checksum, device_batch, make_scheduler

OUT_BASE = ROOT / "revision/DS/runs"


class AblationDualScaleLoss(UnifiedDualScaleLoss):
    """Extends UnifiedDualScaleLoss with 'count_bce' intermediate gate loss & optional non-disjoint mode."""

    def __init__(self, model, *, gate_loss_mode="density_rank", disjoint=True, gate_pos_weight=2.0):
        base_mode = "binary" if gate_loss_mode == "binary" else "density_rank"
        super().__init__(model, gate_pos_weight=gate_pos_weight, gate_loss_mode=base_mode)
        self.custom_gate_mode = gate_loss_mode
        self.disjoint = disjoint

    def forward(self, model, output, batch, occupancy=None, counts=None):
        if not self.disjoint:
            # Zero out drop_global_p4 so Global P4 stays active inside selected tiles too
            output.drop_global_p4 = torch.zeros_like(output.drop_global_p4)
        if occupancy is None or counts is None:
            occupancy, counts = gate_targets_256(batch, output.tile_logits.shape[0])
        res = super().forward(model, output, batch, occupancy=occupancy, counts=counts)
        if self.custom_gate_mode == "count_bce":
            c = counts.float()
            elem_weight = 1.0 + 0.5 * torch.log1p(c)
            res["gate_loss"] = F.binary_cross_entropy_with_logits(
                output.tile_logits.float(),
                occupancy.float(),
                weight=elem_weight,
                pos_weight=self.gate_pos_weight,
                reduction="mean",
            )
        return res


def forward_losses(model, criterion, sample, device, *, training, disjoint):
    images, batch = device_batch(sample, device)
    occupancy, counts = gate_targets_256(batch, images.shape[0])
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(images, tile_counts=counts if training else None, return_raw=True)
    if not disjoint:
        output.drop_global_p4 = torch.zeros_like(output.drop_global_p4)
    losses = criterion(model, output, batch, occupancy, counts)
    hits = occupancy.gather(1, output.tile_indices).sum()
    obj_hits = counts.gather(1, output.tile_indices).sum()
    return (
        torch.stack([losses[name] for name in LOSS_NAMES]),
        torch.stack((hits, occupancy.sum(), obj_hits, counts.sum())),
    )


@torch.no_grad()
def monitor(model, criterion, loader, device, *, disjoint):
    totals = torch.zeros(len(LOSS_NAMES) + 4, device=device)
    count = 0
    for sample in loader:
        losses, gate = forward_losses(model, criterion, sample, device, training=False, disjoint=disjoint)
        n = sample[0].shape[0]
        totals += torch.cat((losses * n, gate))
        count += n
    box, cls, gate, hits, pos, obj_h, obj_t = totals.cpu().tolist()
    return dict(
        box_loss=box / count, cls_loss=cls / count, gate_loss=gate / count,
        total_loss=(box + cls + gate) / count,
        gate_tile_recall=hits / pos if pos else None,
        gate_obj_recall=obj_h / obj_t if obj_t else None,
        images=count,
    )


def train(args):
    device = torch.device(args.device)
    disjoint = not args.no_disjoint
    run_dir = (OUT_BASE / args.name).resolve()

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(1.0, device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    init_sha, data_sha = checksum(T0_640), checksum(DATASET)
    prov = json.loads(BASELINE.read_text(encoding="utf-8"))
    if (init_sha, data_sha) != (prov["init_sha256"], prov["data_sha256"]):
        raise ValueError("Frozen initializer or dataset mismatch")

    train_data = DualScaleDataset(DATASET, "train", augment=True, epochs=args.epochs, close_mosaic=args.close_mosaic, seed=args.seed)
    monitor_data = DualScaleDataset(DATASET, "val")
    options = dict(batch_size=args.batch, pin_memory=True, collate_fn=Stage4FoveaDataset.collate)
    shuffle = torch.Generator()
    loader = DataLoader(train_data, sampler=RandomSampler(train_data, generator=shuffle),
                        num_workers=args.workers, persistent_workers=args.workers > 0, **options)
    monitor_loader = DataLoader(monitor_data, **options)
    steps = 30 if args.smoke else len(loader)

    model = DualScaleSparseDetector.from_checkpoint(T0_640, budget=args.budget).to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model)
    criterion = AblationDualScaleLoss(model, gate_loss_mode=args.gate_loss_mode, disjoint=disjoint)
    groups = optimizer_groups(model, args)
    params_all = [p for g in groups for p in g["params"]]
    optimizer = torch.optim.AdamW(groups, fused=True)
    scheduler = make_scheduler(optimizer, len(loader), args.epochs)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)

    settings = dict(
        name=args.name, smoke=args.smoke, epochs=args.epochs, batch=args.batch, budget=args.budget,
        seed=args.seed, lr_backbone=args.lr_backbone, lr_sparse=args.lr_sparse, lr_gate=args.lr_gate,
        close_mosaic=args.close_mosaic, weight_decay=args.weight_decay,
        gate_loss_mode=args.gate_loss_mode, disjoint_global_p4=disjoint,
        architecture="DualScaleSparseDetector", shape=list(INPUT_SHAPE), tile_px=TILE_PX, halo_px=HALO_PX,
        gate_small_side_px=GATE_SMALL_SIDE_PX, nwd_max_side_px=NWD_MAX_SIDE_PX,
        initializer_sha256=init_sha, dataset_sha256=data_sha,
        torch=str(torch.__version__), cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(device),
    )

    if args.resume and (run_dir / "last.pt").is_file():
        saved = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"], strict=True)
        ema.ema.load_state_dict(saved["ema"], strict=True)
        ema.updates = saved["ema_updates"]
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        manifest, start_epoch = saved["history"], saved["epoch"] + 1
        best_em = manifest["epochs"][manifest["best_epoch"] - 1]["ema_monitor"]
        best = best_em["box_loss"] + best_em["cls_loss"]
        del saved
        print(f"Resumed {args.name} from epoch {start_epoch}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        initial = monitor(ema.ema, criterion, monitor_loader, device, disjoint=disjoint)
        print(f"Initial EMA monitor ({args.name}): {initial}", flush=True)
        manifest = dict(settings=settings, initial_monitor=initial, epochs=[])
        start_epoch, best = 1, float("inf")

    stop_epoch = 1 if args.smoke else args.epochs
    for epoch in range(start_epoch, stop_epoch + 1):
        model.train()
        train_data.set_epoch(epoch)
        shuffle.manual_seed(args.seed + epoch - 1)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        started = perf_counter()
        sum_l = np.zeros(3, dtype=np.float64)
        images_seen, skipped = 0, 0

        for b_idx, sample in enumerate(islice(loader, steps), 1):
            optimizer.zero_grad(set_to_none=True)
            losses, _ = forward_losses(model, criterion, sample, device, training=True, disjoint=disjoint)
            total = losses.sum()
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params_all, max_norm=10.0)
            lv = losses.detach().cpu().numpy()
            if not np.isfinite(lv).all():
                raise FloatingPointError(f"Non-finite loss at E{epoch} b{b_idx}: {lv}")
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() < before:
                skipped += 1
            else:
                ema.update(model)
            scheduler.step()
            n = sample[0].shape[0]
            sum_l += lv * n
            images_seen += n
            if b_idx == 1 or b_idx % (10 if args.smoke else 200) == 0:
                print(f"[{args.name}] E{epoch} b{b_idx}/{steps} box={lv[0]:.3f} cls={lv[1]:.3f} gate={lv[2]:.3f}", flush=True)

        torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        alloc = torch.cuda.max_memory_allocated(device) / (2 ** 20)
        resv = torch.cuda.max_memory_reserved(device) / (2 ** 20)
        val_m = monitor(ema.ema, criterion, monitor_loader, device, disjoint=disjoint)
        t_loss = dict(box_loss=float(sum_l[0] / images_seen), cls_loss=float(sum_l[1] / images_seen),
                      gate_loss=float(sum_l[2] / images_seen), total_loss=float(sum_l.sum() / images_seen))
        summary = dict(
            epoch=epoch, steps=steps, images=images_seen, train_seconds=elapsed,
            mosaic_active=epoch <= args.epochs - args.close_mosaic,
            train_loss=t_loss, ema_monitor=val_m,
            peak_allocated_mib=alloc, peak_reserved_mib=resv, amp_skipped_steps=skipped,
        )
        manifest["epochs"].append(summary)
        save_names = ["last.pt"]
        if epoch in (15, 25):
            save_names.insert(0, f"epoch{epoch}.pt")
        det_loss = val_m["box_loss"] + val_m["cls_loss"]
        if det_loss < best:
            best = det_loss
            manifest["best_epoch"] = epoch
            save_names.insert(0, "best.pt")
        for sname in save_names:
            checkpoint(run_dir / sname, model, ema, optimizer, scheduler, scaler, epoch, val_m, manifest)
        manifest["checkpoint_sha256"] = {
            k: checksum(run_dir / k) for k in ("last.pt", "best.pt", "epoch15.pt", "epoch25.pt") if (run_dir / k).is_file()
        }
        tmp = run_dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tmp.replace(run_dir / "manifest.json")
        print(f"[{args.name}] Epoch {epoch}/{stop_epoch} {elapsed:.1f}s ({alloc:.0f}/{resv:.0f} MiB) train={t_loss['total_loss']:.4f} val_det={det_loss:.4f} gateR={val_m['gate_obj_recall']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--budget", type=int, default=6)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr-backbone", type=float, default=4e-4)
    p.add_argument("--lr-sparse", type=float, default=6e-4)
    p.add_argument("--lr-gate", type=float, default=1.5e-3)
    p.add_argument("--close-mosaic", type=int, default=7)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--gate-loss-mode", choices=("binary", "count_bce", "density_rank"), default="density_rank")
    p.add_argument("--no-disjoint", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
