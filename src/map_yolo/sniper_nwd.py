"""Pixel-space NWD box regression for the YOLO26 crop fine-tune."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import dataclass
from functools import partial

import torch
from ultralytics.data.augment import RandomPerspective
from ultralytics.data.build import build_yolo_dataset
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils import LOGGER
from ultralytics.utils.loss import BboxLoss, E2ELoss
from ultralytics.utils.metrics import bbox_iou
from ultralytics.utils.torch_utils import unwrap_model

from .stage1_train import IGNORE_CLASS, RecallConfig, RecallDataset, RecallLoss, RecallTrainer


def nwd_similarity(pred_xyxy, target_xyxy, *, constant=12.8, eps=1e-7):
    """Compute aligned Gaussian Wasserstein similarity in network input pixels.

    The distance is sqrt(W2^2 + eps) away from identity. Inside the epsilon
    neighborhood, taper its epsilon-only offset to give exact identity with a
    continuous gradient. eps is in squared pixels.
    """
    if not math.isfinite(constant) or constant <= 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError("NWD constant and eps must be finite and positive")
    dtype = torch.promote_types(torch.float32, torch.promote_types(pred_xyxy.dtype, target_xyxy.dtype))
    pred = pred_xyxy.to(dtype)
    target = target_xyxy.to(dtype)
    center_delta = ((pred[..., :2] - target[..., :2]) + (pred[..., 2:] - target[..., 2:])) * 0.5
    pred_wh = (pred[..., 2:] - pred[..., :2]).clamp_min(0)
    target_wh = (target[..., 2:] - target[..., :2]).clamp_min(0)
    squared = center_delta.square().sum(-1) + (pred_wh - target_wh).square().sum(-1) * 0.25
    identity_offset = math.sqrt(eps) * (1 - squared / eps).clamp_min(0).square()
    distance = ((squared + eps).sqrt() - identity_offset).clamp_min(0)
    return torch.exp(-distance / constant)


@dataclass
class SniperConfig(RecallConfig):
    """NWD applies at or below nwd_max_px in sqrt(area) input pixels, or at all sizes if None."""

    use_ignore_regions: bool = True
    decouple_neg_denom: bool = True
    nwd_weight: float = 0.5
    nwd_constant: float = 12.8
    nwd_max_px: float | None = 32.0

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.nwd_weight <= 1:
            raise ValueError("nwd_weight must be in [0, 1]")
        if not math.isfinite(self.nwd_constant) or self.nwd_constant <= 0:
            raise ValueError("nwd_constant must be finite and positive")
        if self.nwd_max_px is not None and (not math.isfinite(self.nwd_max_px) or self.nwd_max_px <= 0):
            raise ValueError("nwd_max_px must be finite and positive or None")


class _HybridBboxLoss(BboxLoss):
    def __init__(self, reg_max, cfg):
        super().__init__(reg_max)
        self.cfg = cfg

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                target_scores_sum, fg_mask, imgsz, stride):
        box, dfl = super().forward(pred_dist, pred_bboxes, anchor_points, target_bboxes, target_scores,
                                   target_scores_sum, fg_mask, imgsz, stride)
        fg_batch, fg_anchor = fg_mask.nonzero(as_tuple=True)
        pred_fg = pred_bboxes[fg_batch, fg_anchor]
        target_fg = target_bboxes[fg_batch, fg_anchor]
        fg_stride = stride[fg_anchor]
        pred_px = pred_fg.to(torch.promote_types(torch.float32, pred_fg.dtype)) * fg_stride
        target_px = target_fg.to(torch.promote_types(torch.float32, target_fg.dtype)) * fg_stride
        blend = self.cfg.nwd_weight
        if self.cfg.nwd_max_px is not None:
            target_area = (target_px[..., 2:] - target_px[..., :2]).clamp_min(0).prod(-1)
            blend = blend * (target_area <= self.cfg.nwd_max_px ** 2)

        # Add the per-anchor difference so the native CIoU and DFL/L1 path stays intact.
        ciou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True).squeeze(-1)
        nwd = nwd_similarity(pred_px, target_px, constant=self.cfg.nwd_constant)
        weight = target_scores[fg_batch, fg_anchor].sum(-1)
        correction = ((ciou - nwd) * blend * weight).sum() / target_scores_sum
        return box + correction, dfl


class SniperLoss(RecallLoss):
    """Use RecallLoss assignment and classification with optional NWD box regression."""

    def __init__(self, model, tal_topk=10, tal_topk2=None, *, cfg: SniperConfig):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2, cfg=cfg)
        if cfg.nwd_weight:
            self.bbox_loss = _HybridBboxLoss(self.reg_max, cfg).to(self.device)


class _SniperPerspective(RandomPerspective):
    """Keep every visible ignore box through mosaic's affine crop and resize."""

    def apply_instances(self, labels, params=None):
        instances = labels["instances"]
        instances.convert_bbox(format="xyxy")
        instances.denormalize(*params["orig_shape"][::-1])
        boxes = instances.bboxes
        cls = labels["cls"].copy()
        matrix = params["M"]
        corners = boxes[:, [0, 1, 2, 3, 0, 3, 2, 1]].reshape(-1, 4, 2)
        depth = corners @ matrix[2, :2] + matrix[2, 2]
        valid = depth.min(axis=1) * depth.max(axis=1) > 0
        instances = instances[valid]
        cls = cls[valid]
        warped = self.apply_bboxes(boxes[valid], matrix)
        area = (warped[:, 2:] - warped[:, :2]).prod(axis=1)
        # Clip a copy. Instances.clip can modify the underlying bbox array in place.
        instances.update(warped.copy())
        instances.clip(*params["size"])
        visible_wh = instances.bboxes[:, 2:] - instances.bboxes[:, :2]
        visible = (visible_wh > 0).all(axis=1)
        fragment = (visible_wh.prod(axis=1) < 0.5 * area) | (visible_wh.min(axis=1) < 2.0)
        cls[fragment] = IGNORE_CLASS
        labels["instances"] = instances[visible]
        labels["cls"] = cls[visible]
        return labels


class _SniperDataset(RecallDataset):
    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment:
            pre = transforms.transforms[0].transforms
            for i, transform in enumerate(pre):
                if isinstance(transform, RandomPerspective):
                    pre[i] = _SniperPerspective(**vars(transform))
                    break
            else:
                raise RuntimeError("Sniper augmentation requires an Ultralytics RandomPerspective transform")
        return transforms


def _with_ignore(data):
    return dict(data, names={**dict(enumerate(data["names"].values())), IGNORE_CLASS: "ignore"})


class _SniperValidator(DetectionValidator):
    def build_dataset(self, img_path, mode="val", batch=None):
        return build_yolo_dataset(self.args, img_path, batch, _with_ignore(self.data), mode=mode,
                                  stride=self.stride)

    def _prepare_batch(self, si, batch):
        prepared = super()._prepare_batch(si, batch)
        positive = prepared["cls"] != IGNORE_CLASS
        prepared["cls"] = prepared["cls"][positive]
        prepared["bboxes"] = prepared["bboxes"][positive]
        return prepared


class SniperTrainer(RecallTrainer):
    """Train the ten VisDrone classes with class 10 available as a loss-only mask."""

    recall_cfg = SniperConfig()
    train_dataset_cls = _SniperDataset

    def __init__(self, *args, cfg=None, **kwargs):
        if cfg is not None:
            self.recall_cfg = cfg
        super().__init__(*args, **kwargs)

    @staticmethod
    def _install_loss(trainer):
        model = unwrap_model(trainer.model)
        loss_fn = partial(SniperLoss, cfg=trainer.recall_cfg)
        is_e2e = getattr(model.model[-1], "one2one_cv2", None) is not None
        criterion = E2ELoss(model, loss_fn=loss_fn) if is_e2e else loss_fn(model)
        model.criterion = criterion
        if trainer.ema is not None:
            # The criterion has no learned parameters and tracks the active E2E loss schedule.
            trainer.ema.ema.criterion = criterion
        LOGGER.info(f"SniperLoss installed: {trainer.recall_cfg.as_dict()}")

    def build_dataset(self, img_path, mode="train", batch=None):
        if mode == "train":
            return super().build_dataset(img_path, mode, batch)
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_yolo_dataset(self.args, img_path, batch, _with_ignore(self.data), mode=mode,
                                  rect=True, stride=stride)

    def get_validator(self):
        return _SniperValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                                _callbacks=self.callbacks)
