"""第四阶段召回优先训练：在 Ultralytics DetectionTrainer 上替换损失与数据变换，网络结构不变。

可单独开关的变量（RecallConfig）：

- ``use_ignore_regions``：标签中类别 10（官方 0 类忽略区、score=0 同类框、11 类 others）不作正样本，
  中心落在其中且未被分配为正样本的锚点不计分类负损失。关闭时这些行被丢弃（第三阶段口径：按背景处理）。
- ``tiny_ignore_px``：训练输入上等效边长低于该值的目标降为忽略（不作正样本，也不作背景负样本），
  降低第一级对极小目标的优先级，但不把它们当背景。0 表示关闭。
- ``size_weight``：(lo, hi, wmax)。正样本的分类与框损失乘以随目标输入尺寸在 lo→hi px（对数）
  从 1 增至 wmax 的权重，提高常规及较大目标的训练权重。None 表示关闭。
- ``env_p``：复杂环境扰动增强的概率（见 corruptions.EnvAugment）。0 表示关闭。

YOLO26 的端到端损失（一对多 + 一对一，E2ELoss）两支都使用同一个替换后的损失。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import partial

import torch

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors

from .corruptions import EnvAugment

IGNORE_CLASS = 10


@dataclass
class RecallConfig:
    use_ignore_regions: bool = False
    tiny_ignore_px: float = 0.0
    size_weight: tuple | None = None
    env_p: float = 0.0

    def as_dict(self):
        return asdict(self)


class RecallLoss(v8DetectionLoss):
    """v8DetectionLoss 的召回优先版本。cfg=RecallConfig()（全关）时与原损失逐项相同。"""

    def __init__(self, model, tal_topk=10, tal_topk2=None, *, cfg: RecallConfig):
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.cfg = cfg

    def _size_weight(self, side):
        lo, hi, wmax = self.cfg.size_weight
        t = ((torch.log2(side.clamp(min=1e-3)) - math.log2(lo)) / (math.log2(hi) - math.log2(lo))).clamp(0, 1)
        return 1 + (wmax - 1) * t

    def get_assigned_targets_and_loss(self, preds, batch, **assign_kwargs):
        cfg = self.cfg
        loss = torch.zeros(3, device=self.device)
        pred_distri = preds["boxes"].permute(0, 2, 1).contiguous()
        pred_scores = preds["scores"].permute(0, 2, 1).contiguous()
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        cls = batch["cls"].view(-1).to(self.device)
        boxes = batch["bboxes"].to(self.device)
        bidx = batch["batch_idx"].view(-1).to(self.device)
        side = torch.sqrt((boxes[:, 2] * imgsz[1]) * (boxes[:, 3] * imgsz[0]))
        is_ign = cls == IGNORE_CLASS
        tiny = (~is_ign) & (side < cfg.tiny_ignore_px) if cfg.tiny_ignore_px > 0 else torch.zeros_like(is_ign)
        pos = ~is_ign & ~tiny
        ign = (is_ign if cfg.use_ignore_regions else torch.zeros_like(is_ign)) | tiny

        targets = torch.cat((bidx[pos].view(-1, 1), cls[pos].view(-1, 1), boxes[pos]), 1)
        targets = self.preprocess(targets, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)
        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)
        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor, gt_labels, gt_bboxes, mask_gt, **assign_kwargs)
        target_scores_sum = target_scores.sum().clamp_(min=1)

        anchor_w = torch.ones(fg_mask.shape, device=self.device, dtype=dtype)
        if cfg.size_weight is not None and gt_bboxes.shape[1]:
            gw = gt_bboxes[..., 2] - gt_bboxes[..., 0]
            gh = gt_bboxes[..., 3] - gt_bboxes[..., 1]
            w_gt = self._size_weight(torch.sqrt(gw.clamp(min=0) * gh.clamp(min=0))).to(dtype)
            anchor_w = torch.where(fg_mask, w_gt.gather(1, target_gt_idx), anchor_w)
        cls_w = anchor_w
        if bool(ign.any()):
            it = torch.cat((bidx[ign].view(-1, 1), cls[ign].view(-1, 1), boxes[ign]), 1)
            it = self.preprocess(it, batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])[..., 1:5]  # (b,M,4) xyxy px
            pts = anchor_points * stride_tensor  # (A,2)
            x, y = pts[:, 0].view(1, 1, -1), pts[:, 1].view(1, 1, -1)
            inside = ((x > it[..., 0:1]) & (x < it[..., 2:3]) & (y > it[..., 1:2]) & (y < it[..., 3:4])).any(1)
            cls_w = torch.where(inside & ~fg_mask, torch.zeros_like(cls_w), cls_w)

        bce = self.bce(pred_scores, target_scores.to(dtype)) * cls_w.unsqueeze(-1)
        if self.class_weights is not None:
            bce = bce * self.class_weights
        loss[1] = bce.sum() / target_scores_sum
        loss[0], loss[2] = self.bbox_loss(pred_distri, pred_bboxes, anchor_points, target_bboxes / stride_tensor,
                                          target_scores * anchor_w.unsqueeze(-1), target_scores_sum, fg_mask,
                                          imgsz, stride_tensor)
        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return ((fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor), loss,
                dict(zip(self.loss_names, loss.detach())))


class RecallDataset(YOLODataset):
    """训练集允许类别 10（忽略框），并可在 Format 之前插入环境扰动。"""

    env_p = 0.0

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self.env_p > 0:
            transforms.transforms.insert(len(transforms.transforms) - 1, EnvAugment(p=self.env_p))
        return transforms


class RecallTrainer(DetectionTrainer):
    """在 on_train_start（EMA 已创建之后）替换训练模型的损失，保存的权重仍是标准 DetectionModel。"""

    recall_cfg = RecallConfig()
    model_builder = None  # 可选：callable(trainer, cfg, weights) -> DetectionModel，用于结构消融

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.add_callback("on_train_start", self._install_loss)

    @staticmethod
    def _install_loss(trainer):
        from ultralytics.utils.torch_utils import unwrap_model

        model = unwrap_model(trainer.model)
        model.criterion = E2ELoss(model, loss_fn=partial(RecallLoss, cfg=trainer.recall_cfg))
        from ultralytics.utils import LOGGER
        LOGGER.info(f"RecallLoss installed: {trainer.recall_cfg.as_dict()}")

    def get_model(self, cfg=None, weights=None, verbose=True):
        if self.model_builder is not None:
            return self.model_builder(self, cfg, weights)
        return super().get_model(cfg, weights, verbose)

    def build_dataset(self, img_path, mode="train", batch=None):
        from ultralytics.utils.torch_utils import unwrap_model

        gs = max(int(unwrap_model(self.model).stride.max()), 32)
        data = dict(self.data)
        if mode == "train":
            names = dict(enumerate(self.data["names"].values())) if isinstance(self.data["names"], dict) \
                else dict(enumerate(self.data["names"]))
            names[IGNORE_CLASS] = "ignore"
            data["names"] = names
        cls = RecallDataset if mode == "train" else YOLODataset
        RecallDataset.env_p = self.recall_cfg.env_p
        cfg = self.args
        return cls(img_path=img_path, imgsz=cfg.imgsz, batch_size=batch, augment=mode == "train", hyp=cfg,
                   rect=cfg.rect or mode == "val", cache=cfg.cache or None, single_cls=False, stride=gs,
                   pad=0.0 if mode == "train" else 0.5, prefix=f"{mode}: ", task=cfg.task, classes=cfg.classes,
                   data=data, fraction=cfg.fraction if mode == "train" else 1.0, tile=cfg.tile)

    def plot_training_labels(self):
        pass
