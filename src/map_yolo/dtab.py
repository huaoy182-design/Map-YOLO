"""C3k2_DTAB：按 YOLO-ROSS（Remote Sensing 2026, 18(17):2997）描述复现的抗干扰特征块。

论文给出的结构（Sec. 2.2）：DTAB = 分组通道自注意力 G-CSA + 中心屏蔽窗口自注意力 M-WSA + FFN，
X1 = X + G-CSA(X)，X2 = X1 + M-WSA(X1)，Xout = X2 + FFN(X2)；d_g=32，窗口 M=8，4 头，FFN 扩张 2，
LayerNorm eps=1e-6；M-WSA 的掩码禁止 token 关注自身（来自 TBSN 盲点去噪），第二个注意力层带 3×3、
膨胀 2 的深度卷积以跨窗口交换信息。C3k2_DTAB 用 DTAB 替换 C3k2 内部的 Bottleneck。

论文未说明、此处自行补全并在报告中注明的细节：
- G-CSA 的 Q/K 做 L2 归一化并乘可学习温度（Restormer 做法），而非论文式中的 1/N 缩放，避免 N 很大时
  softmax 退化为均匀分布；
- 预归一化（pre-norm），FFN 为 1×1 扩张→GELU→1×1；膨胀深度卷积作用于 M-WSA 的输出、投影之前；
- 三个分支的输出投影零初始化，使替换后的块在迁移学习开始时等价于恒等映射。
官方源码未公开（论文称发表后发布），因此这是依据文字描述的复现，不是官方实现。
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=eps)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GCSA(nn.Module):
    def __init__(self, c, dg=32):
        super().__init__()
        self.g = max(1, c // dg)
        self.qkv = nn.Conv2d(c, 3 * c, 1, bias=False)
        self.temp = nn.Parameter(torch.ones(self.g, 1, 1))
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv(x).reshape(b, 3, self.g, c // self.g, h * w).unbind(1)
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1) * self.temp).softmax(-1)  # (b,g,dg,dg) 通道亲和
        return self.proj((attn @ v).reshape(b, c, h, w))


class MWSA(nn.Module):
    def __init__(self, c, heads=4, window=8):
        super().__init__()
        self.h, self.m = heads, window
        self.qkv = nn.Conv2d(c, 3 * c, 1, bias=False)
        self.dw = nn.Conv2d(c, c, 3, padding=2, dilation=2, groups=c)
        self.proj = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        mask = torch.zeros(window * window, window * window)
        mask.fill_diagonal_(float("-inf"))  # 中心屏蔽：token 不关注自身
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x):
        b, c, h, w = x.shape
        m = self.m
        ph, pw = (m - h % m) % m, (m - w % m) % m
        xp = F.pad(x, (0, pw, 0, ph))
        H, W = h + ph, w + pw
        qkv = self.qkv(xp).reshape(b, 3, self.h, c // self.h, H // m, m, W // m, m)
        qkv = qkv.permute(1, 0, 4, 6, 2, 5, 7, 3).reshape(3, -1, self.h, m * m, c // self.h)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * (c // self.h) ** -0.5 + self.mask
        y = attn.softmax(-1) @ v  # (b*nw, heads, m*m, dh)
        y = y.reshape(b, H // m, W // m, self.h, m, m, c // self.h).permute(0, 3, 6, 1, 4, 2, 5)
        y = y.reshape(b, c, H, W)[:, :, :h, :w]
        return self.proj(self.dw(y))


class DTAB(nn.Module):
    def __init__(self, c, dg=32, heads=4, window=8, ffn=2):
        super().__init__()
        self.n1, self.n2, self.n3 = LayerNorm2d(c), LayerNorm2d(c), LayerNorm2d(c)
        self.gcsa = GCSA(c, dg)
        self.mwsa = MWSA(c, heads, window)
        self.ffn = nn.Sequential(nn.Conv2d(c, c * ffn, 1), nn.GELU(), nn.Conv2d(c * ffn, c, 1))
        nn.init.zeros_(self.ffn[-1].weight)
        nn.init.zeros_(self.ffn[-1].bias)

    def forward(self, x):
        x = x + self.gcsa(self.n1(x))
        x = x + self.mwsa(self.n2(x))
        return x + self.ffn(self.n3(x))


def convert_c3k2(module, n_blocks=None):
    """把 C3k2 的内部块（Bottleneck 或 C3k）替换为同通道数的 DTAB，C3k2 的 cv1/cv2 权重保留。"""
    from ultralytics.nn.modules.block import C3k2

    if not isinstance(module, C3k2):
        raise TypeError(type(module))
    c_ = module.c
    count = len(module.m) if n_blocks is None else n_blocks
    module.m = nn.ModuleList(DTAB(c_) for _ in range(count))
    return module


def structure_builder(layers=(6, 8)):
    """返回给 RecallTrainer 使用的模型构建函数：先按常规方式加载预训练权重，再替换指定层。"""

    def build(trainer, cfg, weights):
        from ultralytics.models.yolo.detect import DetectionTrainer

        model = DetectionTrainer.get_model(trainer, cfg, weights, verbose=False)
        for i in layers:
            convert_c3k2(model.model[i])
        model.dtab_layers = tuple(layers)
        return model

    return build
