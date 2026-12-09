"""Controlled 35-epoch Dense YOLO26n trainer matching DualScaleSparseDetector's exact recipe.

Identical to scripts/train_route3_dual_scale.py in:
- Frozen T0_640 initializer & frozen Stage-4 train_pool (4,306 imgs) / train_monitor (80 imgs)
- Augmentations: mosaic=0.8 (close_mosaic=7), scale=(0.5, 1.5), translate=0.1, HSV=(0.015, 0.7, 0.4), flip=0.5
- Assigner & Loss: NWDAwareTaskAlignedAssigner (topk=10, tal_nwd_weight=0.5, tal_nwd_max_px=32, decouple_tal_quality=True),
  NWD-CIoU box regression (box_gain=7.5), ignore-region-masked BCE (cls_gain=0.5)
- Optimizer & Schedule: AdamW, lr=4e-4, weight_decay=5e-4, 1-epoch linear warmup (0.1x), cosine decay (0.05x),
  grad_clip=10.0, AMP FP16 (init_scale=256), ModelEMA (decay=0.9999, tau=2000), effective batch=8
- Checkpoint selection: lowest EMA (box_loss + cls_loss) on train_monitor (80 imgs); saves best.pt, last.pt, epoch15.pt, epoch25.pt
- Full checkpoint resume support (--resume) and isolated output under revision/DS/runs/.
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
from torch import nn
from torch.utils.data import DataLoader, RandomSampler
from ultralytics.nn.modules import Conv, Detect
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.ops import xywh2xyxy, xyxy2xywh
from ultralytics.utils.tal import dist2bbox
from ultralytics.utils.torch_utils import ModelEMA, fuse_conv_and_bn

from map_yolo.fovea_p2 import _anchor_grid
from map_yolo.fovea_p2_train import FLIP_P, HSV_GAINS, TRANSLATE, Stage4FoveaDataset, letterbox
from map_yolo.sniper_nwd import nwd_similarity
from map_yolo.sniper_v2_p2 import NWDAwareTaskAlignedAssigner
from map_yolo.sparse_p3_train import _inside
from map_yolo.stage1_train import IGNORE_CLASS
from train_route3_dual_scale import DUAL_MOSAIC_P, DUAL_SCALE_LIMITS
from train_route3_fovea_p2 import BASELINE, DATASET, T0_640, checksum, device_batch, make_scheduler

OUT_BASE = ROOT / "revision/DS/runs"
NWD_MAX_SIDE_PX = 32.0
LOSS_NAMES = ("box_loss", "cls_loss")


class DenseControlledDataset(Stage4FoveaDataset):
    """Exact mirror of DualScaleDataset parameterized by arbitrary (H, W) static shape."""

    def __init__(self, dataset_yaml, split, *, input_shape: tuple[int, int], augment=False, epochs=35, close_mosaic=7, seed=42):
        super().__init__(dataset_yaml, split, augment=augment, epochs=epochs, close_mosaic=close_mosaic, seed=seed)
        self.input_shape = tuple(input_shape)

    def _mosaic_custom(self, index, rng):
        height, width = self.input_shape
        cx = int(rng.uniform(width * 0.25, width * 0.75))
        cy = int(rng.uniform(height * 0.25, height * 0.75))
        canvas = np.full((height, width, 3), 114, dtype=np.uint8)
        indices = [index, *rng.integers(0, len(self.images), size=3).tolist()]
        boxes_out = []
        for slot, idx in enumerate(indices):
            img, targets = self._load(idx)
            h, w = img.shape[:2]
            scale = min(height / h, width / w)
            rw, rh = round(w * scale), round(h * scale)
            if (rw, rh) != (w, h):
                img = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_LINEAR)
            if slot == 0:
                x1a, y1a, x2a, y2a = max(cx - rw, 0), max(cy - rh, 0), cx, cy
                x1b, y1b, x2b, y2b = rw - (x2a - x1a), rh - (y2a - y1a), rw, rh
            elif slot == 1:
                x1a, y1a, x2a, y2a = cx, max(cy - rh, 0), min(cx + rw, width), cy
                x1b, y1b, x2b, y2b = 0, rh - (y2a - y1a), min(rw, x2a - x1a), rh
            elif slot == 2:
                x1a, y1a, x2a, y2a = max(cx - rw, 0), cy, cx, min(height, cy + rh)
                x1b, y1b, x2b, y2b = rw - (x2a - x1a), 0, rw, min(rh, y2a - y1a)
            else:
                x1a, y1a, x2a, y2a = cx, cy, min(cx + rw, width), min(height, cy + rh)
                x1b, y1b, x2b, y2b = 0, 0, min(rw, x2a - x1a), min(rh, y2a - y1a)
            canvas[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            padw, padh = x1a - x1b, y1a - y1b
            if len(targets):
                t = targets.copy()
                t[:, 1:] *= (rw / w, rh / h, rw / w, rh / h)
                t[:, 1:] += (padw, padh, padw, padh)
                boxes_out.append(t)
        merged = np.concatenate(boxes_out, axis=0) if boxes_out else np.zeros((0, 5), dtype=np.float32)
        return canvas, self._clip(merged, width, height)

    def _affine_custom(self, image, targets, rng):
        height, width = self.input_shape
        sh, sw = image.shape[:2]
        gain = rng.uniform(*DUAL_SCALE_LIMITS)
        x, y = rng.uniform(0.5 - TRANSLATE, 0.5 + TRANSLATE, 2) * (width, height)
        dx, dy = x - gain * sw / 2, y - gain * sh / 2
        matrix = np.array(((gain, 0, dx), (0, gain, dy)), dtype=np.float32)
        image = cv2.warpAffine(image, matrix, (width, height), borderValue=(114,) * 3)
        targets[:, 1:] *= gain
        targets[:, 1:] += (dx, dy, dx, dy)
        return image, targets

    def __getitem__(self, index: int):
        height, width = self.input_shape
        mosaic = False
        if self.augment:
            cv2.setNumThreads(0)
            epoch = int(self.epoch)
            rng = np.random.default_rng((self.seed, epoch, index))
            mosaic = epoch <= self.epochs - self.close_mosaic and rng.random() < DUAL_MOSAIC_P
        if mosaic:
            image, targets = self._mosaic_custom(index, rng)
            long_side = max(self.input_shape)
        else:
            image, targets = self._load(index)
            h, w = image.shape[:2]
            image, gain, (left, top), long_side = letterbox(image, self.input_shape)
            rw, rh = round(w * gain), round(h * gain)
            targets[:, 1:] *= (rw / w, rh / h, rw / w, rh / h)
            targets[:, 1:] += (left, top, left, top)
        if self.augment:
            image, targets = self._affine_custom(image, targets, rng)
            image = self._hsv(image, rng)
        targets = self._clip(targets, width, height)
        if self.augment and rng.random() < FLIP_P:
            image = image[:, ::-1]
            targets[:, [1, 3]] = width - targets[:, [3, 1]]
        targets[:, 1:] = xyxy2xywh(targets[:, 1:]) / (width, height, width, height)
        rgb_chw = np.ascontiguousarray(image[:, :, ::-1].transpose(2, 0, 1))
        return torch.from_numpy(rgb_chw), torch.from_numpy(targets), float(long_side) / float(max(self.input_shape))


class ControlledDenseDetector(nn.Module):
    """Exact YOLO26n dense one-to-many detector matching DualScaleSparseDetector's backbone/head."""

    def __init__(self, backbone: nn.Module, input_shape: tuple[int, int]):
        super().__init__()
        layers = backbone.model
        head = layers[-1]
        if len(layers) != 24 or not isinstance(head, Detect) or head.reg_max != 1:
            raise ValueError("Expected YOLO26n L00-L23 direct-distance Detect head")
        self.model = layers
        self.save = frozenset(backbone.save)
        self.args = backbone.args
        self.nc = head.nc
        self.input_shape = tuple(input_shape)
        head.end2end = False
        for name in ("one2one_cv2", "one2one_cv3"):
            side_head = getattr(head, name, None)
            if side_head is not None:
                side_head.requires_grad_(False)
        strides = (8, 16, 32)
        shapes = [(self.input_shape[0] // s, self.input_shape[1] // s) for s in strides]
        anc, st = _anchor_grid(shapes, strides, head.stride)
        self.register_buffer("anchors", anc.T.contiguous(), persistent=False)  # (N, 2)
        self.register_buffer("strides", st.T.contiguous(), persistent=False)   # (N, 1)

    @classmethod
    def from_checkpoint(cls, weights: str | Path, input_shape: tuple[int, int]):
        ckpt = torch.load(Path(weights).resolve(strict=True), map_location="cpu", weights_only=False)
        backbone = ckpt.get("ema") or ckpt["model"]
        return cls(backbone.float().requires_grad_(True), input_shape)

    def fuse(self):
        if self.training:
            raise ValueError("Switch to eval before fusing Conv and BatchNorm")
        self.model[-1].fuse()
        for m in list(self.modules()):
            if isinstance(m, Conv) and hasattr(m, "bn"):
                m.conv = fuse_conv_and_bn(m.conv, m.bn)
                del m.bn
                m.forward = m.forward_fuse
        return self

    def forward_raw(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        outputs = {}
        for idx in range(23):
            layer = self.model[idx]
            if isinstance(layer.f, list):
                x = [x if s == -1 else outputs[s] for s in layer.f]
            elif layer.f != -1:
                x = outputs[layer.f]
            x = layer(x)
            if idx in self.save:
                outputs[idx] = x
        head = self.model[-1]
        feats = [outputs[i] for i in head.f]
        return head.forward_head(feats, **head.one2many)

    def decode(self, raw: dict[str, torch.Tensor]) -> torch.Tensor:
        boxes = dist2bbox(raw["boxes"], self.anchors.T, xywh=True, dim=1) * self.strides.T
        scores = raw["scores"].sigmoid()
        return torch.cat((boxes, scores), dim=1)

    def forward(self, x: torch.Tensor, *, return_raw: bool = False):
        raw = self.forward_raw(x)
        return raw if (self.training or return_raw) else self.decode(raw)


class _DenseAssigner(NWDAwareTaskAlignedAssigner):
    def forward(self, pd_scores, pd_bboxes, anc_points, gt_labels, gt_bboxes, mask_gt):
        return super().forward(pd_scores, pd_bboxes, None, gt_labels, gt_bboxes, mask_gt, world_centers=anc_points)

    def get_pos_mask(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, anc_points, mask_gt, *, world_centers):
        lower, upper = gt_bboxes.chunk(2, dim=-1)
        centers = (lower + upper) * 0.5
        half_wh = (upper - lower).clamp_min(self.stride_val) * 0.5
        candidates = _inside(world_centers, centers - half_wh, centers + half_wh) & mask_gt
        alignment, overlaps = self.get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, candidates)
        topk = self.select_topk_candidates(alignment, topk_mask=mask_gt.expand(-1, -1, self.topk))
        return topk.mul_(candidates), alignment, overlaps


def _padded_targets_for_shape(batch, batch_size, reference, input_shape: tuple[int, int]):
    """Pack normalized targets into per-image world-pixel rows for an arbitrary (H, W) shape."""
    height, width = input_shape
    indices = batch["batch_idx"].flatten().long()
    order = indices.argsort(stable=True)
    indices = indices[order]
    counts = torch.bincount(indices, minlength=batch_size)
    max_gt = int(counts.max()) if counts.numel() else 0
    targets = reference.new_zeros((batch_size, max_gt, 5))
    if indices.numel():
        slots = torch.arange(indices.numel(), device=indices.device) - (counts.cumsum(0) - counts)[indices]
        xyxy = xywh2xyxy(batch["bboxes"].float() * reference.new_tensor((width, height, width, height)))
        targets[indices, slots] = torch.cat((batch["cls"].reshape(-1, 1), xyxy), dim=-1)[order]
    return targets.split((1, 4), dim=-1)


class UnifiedDenseLoss(nn.Module):
    """Exact Dense counterpart of UnifiedDualScaleLoss (same NWD-TAL, NWD-CIoU, ignore-masked BCE)."""

    def __init__(self, model: ControlledDenseDetector, *, nwd_max_px: float = NWD_MAX_SIDE_PX):
        super().__init__()
        self.nwd_max_px = nwd_max_px
        self.assigner = _DenseAssigner(
            topk=10, num_classes=model.nc, alpha=0.5, beta=6.0,
            stride=[8, 16, 32], tal_nwd_weight=0.5, tal_nwd_max_px=nwd_max_px, decouple_tal_quality=True,
        )
        hyp = model.args if isinstance(model.args, dict) else vars(model.args)
        self.box_gain, self.cls_gain = hyp["box"], hyp["cls"]

    def forward(self, model: ControlledDenseDetector, raw: dict[str, torch.Tensor], batch: dict):
        distances = raw["boxes"].transpose(1, 2).float()
        logits = raw["scores"].transpose(1, 2).float()
        b = logits.shape[0]
        anchor_points = model.anchors.float().expand(b, -1, -1)
        stride_tensor = model.strides.float()
        points_world = anchor_points * stride_tensor
        boxes_world = dist2bbox(distances, anchor_points, xywh=False) * stride_tensor

        labels, gt_bboxes = _padded_targets_for_shape(batch, b, logits, model.input_shape)
        ignore = labels == IGNORE_CLASS
        valid = ((gt_bboxes[..., 2:] - gt_bboxes[..., :2]) > 0).all(-1, keepdim=True) & ~ignore
        labels = labels.masked_fill(ignore, 0)

        _, target_boxes, target_scores, foreground, _ = self.assigner(
            logits.detach().sigmoid(), boxes_world.detach(), points_world, labels, gt_bboxes, valid
        )
        ignore_img, ignore_gt = ignore.squeeze(-1).nonzero(as_tuple=True)
        ignored = gt_bboxes[ignore_img, ignore_gt]
        lower, upper = ignored[:, None, :].chunk(2, dim=-1)
        inside = _inside(points_world[ignore_img], lower, upper).squeeze(1)
        ignored_anchors = torch.zeros_like(foreground, dtype=torch.int32)
        ignored_anchors.index_add_(0, ignore_img, inside.int())
        masked_cls = (ignored_anchors > 0) & ~foreground

        denom = target_scores.sum().clamp_min(1.0)
        per_anchor = F.binary_cross_entropy_with_logits(logits, target_scores, reduction="none").sum(-1)
        cls = per_anchor.masked_fill(masked_cls, 0).sum() / denom

        if foreground.any():
            pred, target = boxes_world[foreground], target_boxes[foreground]
            ciou = bbox_iou(pred, target, xywh=False, CIoU=True).squeeze(-1)
            nwd = nwd_similarity(pred, target, constant=self.assigner.nwd_constant)
            blend = 0.5 * ((target[:, 2:] - target[:, :2]).prod(-1) <= self.nwd_max_px ** 2)
            quality = ciou + blend * (nwd - ciou)
            box = ((1 - quality) * target_scores[foreground].sum(-1)).sum() / denom
        else:
            box = boxes_world.sum() * 0.0
        return dict(box_loss=box * self.box_gain, cls_loss=cls * self.cls_gain)


@torch.no_grad()
def monitor(model, criterion, loader, device):
    totals = torch.zeros(2, device=device)
    count = 0
    for sample in loader:
        images, batch = device_batch(sample, device)
        with torch.autocast("cuda", dtype=torch.float16):
            raw = model(images, return_raw=True)
        losses = criterion(model, raw, batch)
        n = images.shape[0]
        totals += torch.stack((losses["box_loss"], losses["cls_loss"])) * n
        count += n
    box, cls = totals.cpu().tolist()
    return dict(box_loss=box / count, cls_loss=cls / count, total_loss=(box + cls) / count, images=count)


def save_ckpt(path: Path, model, ema, optimizer, scheduler, scaler, epoch, validation, history):
    tmp = path.with_suffix(".pt.tmp")
    torch.save(
        dict(
            epoch=epoch,
            settings=history["settings"],
            model=model.state_dict(),
            ema=ema.ema.state_dict(),
            ema_updates=ema.updates,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            scaler=scaler.state_dict(),
            validation=validation,
            history=history,
        ),
        tmp,
    )
    tmp.replace(path)


def train(args):
    device = torch.device(args.device)
    input_shape = (args.height, args.width)
    # Scale NWD max side proportionally with long side relative to 1280 so physical object threshold stays fixed (~16px@640ref)
    nwd_max_px = NWD_MAX_SIDE_PX * (max(input_shape) / 1280.0)
    run_dir = (OUT_BASE / args.name).resolve()

    cv2.setNumThreads(0)
    torch.set_num_threads(2)
    torch.cuda.set_device(device)
    torch.cuda.set_per_process_memory_fraction(1.0, device)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    init_sha, data_sha = checksum(T0_640), checksum(DATASET)
    prov = json.loads(BASELINE.read_text(encoding="utf-8"))
    if (init_sha, data_sha) != (prov["init_sha256"], prov["data_sha256"]):
        raise ValueError("Frozen initializer or dataset differs from frozen T0_1280 provenance")

    train_data = DenseControlledDataset(DATASET, "train", input_shape=input_shape, augment=True, epochs=args.epochs, close_mosaic=args.close_mosaic, seed=args.seed)
    monitor_data = DenseControlledDataset(DATASET, "val", input_shape=input_shape)
    assert len(monitor_data) == 80

    accum = max(1, args.effective_batch // args.batch)
    assert args.batch * accum == args.effective_batch, "effective_batch must be divisible by micro batch"

    options = dict(batch_size=args.batch, pin_memory=True, collate_fn=Stage4FoveaDataset.collate)
    shuffle = torch.Generator()
    loader = DataLoader(train_data, sampler=RandomSampler(train_data, generator=shuffle),
                        num_workers=args.workers, persistent_workers=args.workers > 0, **options)
    monitor_loader = DataLoader(monitor_data, **options)
    opt_steps_per_epoch = (len(loader) + accum - 1) // accum
    steps = 30 if args.smoke else len(loader)

    model = ControlledDenseDetector.from_checkpoint(T0_640, input_shape).to(device, memory_format=torch.channels_last)
    ema = ModelEMA(model)
    criterion = UnifiedDenseLoss(model, nwd_max_px=nwd_max_px)

    params_all = [p for p in model.model.parameters() if p.requires_grad]
    groups = [
        dict(params=[p for p in params_all if p.ndim > 1], lr=args.lr, weight_decay=args.weight_decay),
        dict(params=[p for p in params_all if p.ndim <= 1], lr=args.lr, weight_decay=0.0),
    ]
    optimizer = torch.optim.AdamW(groups, fused=True)
    scheduler = make_scheduler(optimizer, opt_steps_per_epoch, args.epochs)
    scaler = torch.amp.GradScaler("cuda", init_scale=256)

    settings = dict(
        name=args.name, smoke=args.smoke, architecture="ControlledDenseDetector",
        shape=list(input_shape), epochs=args.epochs, batch=args.batch, effective_batch=args.effective_batch,
        grad_accum=accum, workers=args.workers, seed=args.seed, lr=args.lr, close_mosaic=args.close_mosaic,
        weight_decay=args.weight_decay, nwd_max_side_px=nwd_max_px,
        precision="amp_fp16", optimizer="AdamW", warmup_epochs=1, warmup_start_factor=0.1,
        cosine_final_factor=0.05, grad_clip=10.0, amp_initial_scale=256, ema_decay=0.9999, ema_tau=2000,
        train_images=len(train_data), monitor_images=len(monitor_data),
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
        best = manifest["epochs"][manifest["best_epoch"] - 1]["ema_monitor"]["total_loss"]
        del saved
        print(f"Resumed {args.name} from epoch {start_epoch}", flush=True)
    else:
        run_dir.mkdir(parents=True, exist_ok=True)
        initial = monitor(ema.ema, criterion, monitor_loader, device)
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
        optimizer.zero_grad(set_to_none=True)
        sum_box, sum_cls, images_seen, skipped = 0.0, 0.0, 0, 0

        for b_idx, sample in enumerate(islice(loader, steps), 1):
            images, batch = device_batch(sample, device)
            with torch.autocast("cuda", dtype=torch.float16):
                raw = model(images, return_raw=True)
            losses = criterion(model, raw, batch)
            total = (losses["box_loss"] + losses["cls_loss"]) / accum
            scaler.scale(total).backward()

            n = images.shape[0]
            bv, cv = float(losses["box_loss"].detach().item()), float(losses["cls_loss"].detach().item())
            if not (np.isfinite(bv) and np.isfinite(cv)):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch} batch {b_idx}: {bv}, {cv}")
            sum_box += bv * n; sum_cls += cv * n; images_seen += n

            if b_idx % accum == 0 or b_idx == steps:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params_all, max_norm=10.0)
                before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() < before:
                    skipped += 1
                else:
                    ema.update(model)
                scheduler.step()

            if b_idx == 1 or b_idx % (10 if args.smoke else 200) == 0:
                print(f"[{args.name}] E{epoch} b{b_idx}/{steps} box={bv:.3f} cls={cv:.3f} lr={optimizer.param_groups[0]['lr']:.6f}", flush=True)

        torch.cuda.synchronize(device)
        elapsed = perf_counter() - started
        alloc = torch.cuda.max_memory_allocated(device) / (2 ** 20)
        resv = torch.cuda.max_memory_reserved(device) / (2 ** 20)
        val_m = monitor(ema.ema, criterion, monitor_loader, device)
        t_loss = dict(box_loss=sum_box / images_seen, cls_loss=sum_cls / images_seen, total_loss=(sum_box + sum_cls) / images_seen)
        summary = dict(
            epoch=epoch, steps=steps, images=images_seen, train_seconds=elapsed,
            projected_full_epoch_seconds=elapsed * len(train_data) / images_seen,
            mosaic_active=epoch <= args.epochs - args.close_mosaic,
            train_loss=t_loss, ema_monitor=val_m,
            peak_allocated_mib=alloc, peak_reserved_mib=resv, amp_skipped_steps=skipped,
        )
        manifest["epochs"].append(summary)
        save_names = ["last.pt"]
        if epoch in (15, 25):
            save_names.insert(0, f"epoch{epoch}.pt")
        if val_m["total_loss"] < best:
            best = val_m["total_loss"]
            manifest["best_epoch"] = epoch
            save_names.insert(0, "best.pt")
        for sname in save_names:
            save_ckpt(run_dir / sname, model, ema, optimizer, scheduler, scaler, epoch, val_m, manifest)
        manifest["checkpoint_sha256"] = {
            k: checksum(run_dir / k) for k in ("last.pt", "best.pt", "epoch15.pt", "epoch25.pt") if (run_dir / k).is_file()
        }
        tmp = run_dir / "manifest.json.tmp"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        tmp.replace(run_dir / "manifest.json")
        print(f"[{args.name}] Epoch {epoch}/{stop_epoch} {elapsed:.1f}s ({alloc:.0f}/{resv:.0f} MiB) train={t_loss['total_loss']:.4f} val={val_m['total_loss']:.4f} best={best:.4f}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", required=True)
    p.add_argument("--height", type=int, required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--effective-batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--close-mosaic", type=int, default=7)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
