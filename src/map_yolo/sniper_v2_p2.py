"""Priority 1: Sniper v2 with P2-P3-P4 stride-4 head and NWD-Aware Task-Aligned Label Assignment."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import E2ELoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.tal import TaskAlignedAssigner
from ultralytics.utils.torch_utils import unwrap_model

from .sniper_nwd import SniperConfig, SniperLoss, SniperTrainer, nwd_similarity


@dataclass
class SniperV2Config(SniperConfig):
    """Extends SniperConfig with pixel-space NWD blending inside TaskAlignedAssigner."""

    tal_nwd_weight: float = 0.5
    tal_nwd_max_px: float | None = 32.0
    decouple_tal_quality: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.tal_nwd_weight) or not 0.0 <= self.tal_nwd_weight <= 1.0:
            raise ValueError("tal_nwd_weight must be in [0, 1]")
        if self.tal_nwd_max_px is not None and (not math.isfinite(self.tal_nwd_max_px) or self.tal_nwd_max_px <= 0):
            raise ValueError("tal_nwd_max_px must be finite and positive or None")


class NWDAwareTaskAlignedAssigner(TaskAlignedAssigner):
    """TaskAlignedAssigner that blends CIoU with pixel-space NWD for tiny GT targets."""

    def __init__(self, *args, tal_nwd_weight: float = 0.5, nwd_constant: float = 12.8,
                 tal_nwd_max_px: float | None = 32.0, decouple_tal_quality: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.tal_nwd_weight = float(tal_nwd_weight)
        self.nwd_constant = float(nwd_constant)
        self.tal_nwd_max_px = tal_nwd_max_px
        self.decouple_tal_quality = decouple_tal_quality

    def iou_calculation(self, gt_bboxes, pd_bboxes):
        ciou = bbox_iou(gt_bboxes, pd_bboxes, xywh=False, CIoU=True).squeeze(-1).clamp_(0)
        if self.decouple_tal_quality or self.tal_nwd_weight <= 0.0:
            return ciou
        return self._blend_ciou(ciou, gt_bboxes, pd_bboxes)

    def _blend_ciou(self, ciou, gt_bboxes, pd_bboxes):
        nwd = nwd_similarity(pd_bboxes, gt_bboxes, constant=self.nwd_constant).to(ciou.dtype)
        if self.tal_nwd_max_px is None:
            w = self.tal_nwd_weight
        else:
            gt_area = (gt_bboxes[..., 2:] - gt_bboxes[..., :2]).clamp_min(0).prod(-1)
            w = self.tal_nwd_weight * (gt_area <= self.tal_nwd_max_px ** 2).to(ciou.dtype)
        return ((1.0 - w) * ciou + w * nwd).clamp_(0.0, 1.0)

    def get_box_metrics(self, pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, **extra):
        if not self.decouple_tal_quality or self.tal_nwd_weight <= 0.0:
            return super().get_box_metrics(pd_scores, pd_bboxes, gt_labels, gt_bboxes, mask_gt, **extra)

        # Compute both metrics only for the eligible (batch, GT, anchor) triples.
        batch, target, anchor = mask_gt.bool().nonzero(as_tuple=True)
        gt, pred = gt_bboxes[batch, target], pd_bboxes[batch, anchor]
        scores = pd_scores[batch, anchor, gt_labels[batch, target, 0].long()]
        ciou = self.iou_calculation(gt, pred)
        blended = self._blend_ciou(ciou, gt, pred)
        alignment = scores.pow(self.alpha) * blended.pow(self.beta)

        flat = (batch * mask_gt.shape[1] + target) * mask_gt.shape[2] + anchor
        align_metric = alignment.new_zeros(mask_gt.numel()).scatter_(0, flat, alignment).view_as(mask_gt)
        overlaps = ciou.new_zeros(mask_gt.numel()).scatter_(0, flat, ciou).view_as(mask_gt)
        return align_metric, overlaps


class SniperV2Loss(SniperLoss):
    """SniperLoss with NWD-Aware TaskAlignedAssigner for tiny-object positive assignment."""

    def __init__(self, model, tal_topk=10, tal_topk2=None, *, cfg: SniperV2Config):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2, cfg=cfg)
        if cfg.tal_nwd_weight > 0.0:
            old = self.assigner
            self.assigner = NWDAwareTaskAlignedAssigner(
                topk=old.topk,
                num_classes=old.num_classes,
                alpha=old.alpha,
                beta=old.beta,
                stride=old.stride,
                eps=old.eps,
                topk2=old.topk2,
                tal_nwd_weight=cfg.tal_nwd_weight,
                nwd_constant=cfg.nwd_constant,
                tal_nwd_max_px=cfg.tal_nwd_max_px,
                decouple_tal_quality=cfg.decouple_tal_quality,
            )


def transfer_t0_backbone_weights(target_model, init_checkpoint: Path) -> dict:
    """Copy all shape-compatible tensors from a pretrained T0_640 checkpoint into target_model."""
    ckpt = torch.load(str(init_checkpoint), map_location="cpu", weights_only=False)
    source_model = ckpt.get("ema") or ckpt.get("model")
    if source_model is None:
        raise ValueError(f"Checkpoint missing model/ema state: {init_checkpoint}")
    src_state = source_model.float().state_dict()
    dst_state = target_model.state_dict()
    matched = {}
    skipped = []
    for k, v in src_state.items():
        if k in dst_state and dst_state[k].shape == v.shape:
            matched[k] = v.to(dtype=dst_state[k].dtype)
        else:
            skipped.append(k)
    dst_state.update(matched)
    target_model.load_state_dict(dst_state, strict=False)
    stats = dict(
        transferred_tensors=len(matched),
        total_target_tensors=len(dst_state),
        skipped_source_tensors=len(skipped),
        transferred_params=int(sum(v.numel() for v in matched.values())),
        total_target_params=int(sum(v.numel() for v in dst_state.values())),
    )
    LOGGER.info(
        f"Transferred {stats['transferred_tensors']}/{stats['total_target_tensors']} tensors "
        f"({stats['transferred_params']:,}/{stats['total_target_params']:,} params) from {init_checkpoint.name}"
    )
    return stats


class SniperV2Trainer(SniperTrainer):
    """Trainer installing SniperV2Loss (NWD-TAL + NWD-Reg) and optional T0_640 weight transfer."""

    recall_cfg = SniperV2Config()
    transfer_init_path: Path | None = None
    transfer_stats: dict | None = None

    def __init__(self, *args, cfg=None, transfer_init: Path | None = None, **kwargs):
        if transfer_init is not None:
            self.transfer_init_path = Path(transfer_init)
        super().__init__(*args, cfg=cfg, **kwargs)

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
        if self.transfer_init_path is not None:
            self.transfer_stats = transfer_t0_backbone_weights(model, self.transfer_init_path)
        return model

    @staticmethod
    def _install_loss(trainer):
        model = unwrap_model(trainer.model)
        loss_fn = partial(SniperV2Loss, cfg=trainer.recall_cfg)
        is_e2e = getattr(model.model[-1], "one2one_cv2", None) is not None
        criterion = E2ELoss(model, loss_fn=loss_fn) if is_e2e else loss_fn(model)
        model.criterion = criterion
        if trainer.ema is not None:
            trainer.ema.ema.criterion = criterion
        LOGGER.info(f"SniperV2Loss installed: {trainer.recall_cfg.as_dict()}")
