"""第一阶段尺度训练使用增强后输入图上的像素尺度。"""

import math

import torch


MODES = ("uniform", "hard_ignore", "step_weight", "sigmoid_weight")


def effective_sides(boxes, input_hw):
    """YOLO 格式的宽和高相对当前输入归一化。返回等效边长和最短边。"""
    wh = boxes[..., 2:4].float() * input_hw[[1, 0]].float()
    return wh.prod(dim=-1).clamp_min(0).sqrt(), wh.amin(dim=-1)


def scale_weights(side, mode, threshold, small_weight, sharpness):
    """分段及连续模式均保留小目标正样本，权重限制在 [small_weight, 1]。"""
    if mode == "step_weight":
        return torch.where(side < threshold, small_weight, 1.0)
    # 对数尺度下阈值是过渡中点，等比变化在阈值两侧对称。
    transition = torch.sigmoid(sharpness * torch.log2(side.clamp_min(1e-6) / threshold))
    return small_weight + (1 - small_weight) * transition


def validate_policy(mode, threshold, small_weight, sharpness):
    if mode not in MODES or not all(map(math.isfinite, (threshold, small_weight, sharpness))):
        raise ValueError("尺度训练配置无效")
    if threshold <= 0 or not 0 < small_weight <= 1 or sharpness <= 0:
        raise ValueError("阈值和过渡斜率须为正数，最小正样本权重须在 (0, 1] 内")
