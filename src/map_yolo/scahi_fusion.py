# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Fraunhofer IOSB
#
# SCAHI - Slicing with Coverage-Aware Hyper Inference.
# If you use SCAHI, please cite:
#   S. Becker, J. Bayer, D. Münch, W. Hübner. When Does Sliced Inference Pay Off? Resolution, Tiling and Dense Fusion
#   for Small Object Detection. arXiv:2611.12657, 2026.
"""SCAHI F2 fusion adapted from scalespace_torch.py for Map-YOLO's dense heads."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray

if TYPE_CHECKING:
    from .canvas_packing import CanvasSlot
    from .stage1 import Prepared


class Detection(TypedDict):
    xyxy: list[float]
    confidence: float
    class_id: int


class _SlotLayout(Protocol):
    @property
    def slots(self) -> Sequence[CanvasSlot]: ...


type Window = tuple[int, int, int, int]
type DenseInput = torch.Tensor | NDArray | Sequence

EPS = 1e-6
SIGMA0 = 2.0
DT = torch.float64
BORDER_BUDGET = 1 << 25
PAIR_BUDGET = 1 << 24
BLOCK = 1024


@dataclass(frozen=True)
class SCAHIParams:
    tau_splat: float = 0.005
    tau_peak: float = 0.001
    cell_factor: float = 5.0
    bins_per_oct: int = 5
    top_k: int = 500
    classes_per_peak: int = 3
    iou_cluster: float = 0.5

    def __post_init__(self) -> None:
        if not (0 < self.tau_splat <= 1 and 0 < self.tau_peak <= 1
                and math.isfinite(self.cell_factor) and self.cell_factor > 0
                and self.bins_per_oct > 0 and self.top_k >= 0 and self.classes_per_peak > 0
                and 0 < self.iou_cluster <= 1):
            raise ValueError("Invalid SCAHI fusion parameters")


PRESET_VISDRONE_F5 = SCAHIParams()
PRESET_YOLO26_REFINED_F13 = SCAHIParams(tau_splat=0.00125, cell_factor=13.0, bins_per_oct=7)


def dense_from_whole(
    raw: torch.Tensor, prepared: Prepared, *, nc: int = 10, tau_splat: float = 0.00125,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract filtered xyxy boxes and class vectors in original image coordinates."""
    from ultralytics.utils.ops import scale_boxes, xywh2xyxy

    if raw.ndim != 3 or raw.shape[0] != 1 or not 0 < nc <= raw.shape[1] - 4:
        raise ValueError("Expected one-to-many output of shape (1, 4 + nc, anchors)")
    probs = raw[0, 4:4 + nc].T.float()
    keep = probs.amax(dim=1) >= tau_splat
    boxes = xywh2xyxy(raw[0, :4].T[keep].float())
    boxes = scale_boxes(prepared.input_shape, boxes, prepared.shape)
    probs = probs[keep]
    valid = ((boxes[:, 2:] > boxes[:, :2]).all(dim=1)
             & torch.isfinite(boxes).all(dim=1) & torch.isfinite(probs).all(dim=1))
    return boxes[valid], probs[valid]


def dense_from_tile(
    raw: torch.Tensor, prepared: Prepared, window: Window, tile_index: int, *,
    nc: int = 10, tau_splat: float = 0.00125,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract a sequential tile's predictions and undo the crop offset."""
    boxes, probs = dense_from_whole(raw, prepared, nc=nc, tau_splat=tau_splat)
    x, y = window[:2]
    boxes += boxes.new_tensor((x, y, x, y))
    return boxes, probs, torch.full((len(boxes),), tile_index, dtype=torch.long, device=boxes.device)


def dense_from_packed_canvas(
    raw: torch.Tensor, prepared: Prepared, layout: Sequence[CanvasSlot] | _SlotLayout, *,
    nc: int = 10, tau_splat: float = 0.00125, gutter_tol_px: float = 4.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the center assignment, gutter and clipping rules of unpack_canvas_detections."""
    if not math.isfinite(gutter_tol_px) or gutter_tol_px < 0:
        raise ValueError("Gutter tolerance must be finite and nonnegative")
    slots = tuple(getattr(layout, "slots", layout))
    if sorted(slot.window_index for slot in slots) != list(range(len(slots))):
        raise ValueError("Layout indices must identify each window once")
    boxes, probs = dense_from_whole(raw, prepared, nc=nc, tau_splat=tau_splat)
    if not slots or not len(boxes):
        return boxes[:0], probs[:0], torch.empty(0, dtype=torch.long, device=raw.device)

    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    bounds = boxes.new_tensor([slot.slot_xyxy for slot in slots])
    starts, ends = bounds[:, :2], bounds[:, 2:]
    contains = ((centers[:, None] >= starts) & (centers[:, None] < ends)).all(dim=2)
    # The original unpacker permits gray-only spill and rejects penetration into
    # a neighboring active slot beyond tolerance on its separating axes.
    separation = (starts[None] >= ends[:, None]) | (ends[None] <= starts[:, None])
    tolerance = separation.to(boxes.dtype) * gutter_tol_px
    intersection = torch.minimum(boxes[:, None, 2:], ends) - torch.maximum(boxes[:, None, :2], starts)
    penetrates = (intersection[:, None] > tolerance).all(dim=3)
    neighbors = ~torch.eye(len(slots), dtype=torch.bool, device=boxes.device)
    number, anchor = torch.nonzero((contains & ~(penetrates & neighbors).any(dim=2)).T, as_tuple=True)

    windows = boxes.new_tensor([slot.window_xyxy for slot in slots])
    scales = boxes.new_tensor([(slot.scale_x, slot.scale_y) * 2 for slot in slots])
    lower = starts[number].repeat(1, 2)
    upper = ends[number].repeat(1, 2)
    offset = windows[number, :2].repeat(1, 2)
    clipped = torch.clamp(boxes[anchor], min=lower, max=upper)
    mapped = torch.clamp((clipped - lower) / scales[number] + offset,
                         min=offset, max=windows[number, 2:].repeat(1, 2))
    valid = (mapped[:, 2:] > mapped[:, :2]).all(dim=1)
    ids = torch.tensor([slot.window_index for slot in slots], device=boxes.device)
    return mapped[valid], probs[anchor[valid]], ids[number[valid]]


def _key(j: torch.Tensor, ix: torch.Tensor, iy: torch.Tensor, bits: int) -> torch.Tensor:
    mask = (1 << bits) - 1
    return (j << (2 * bits)) | (ix.clamp(0, mask) << bits) | iy.clamp(0, mask)


def _cell(j: torch.Tensor, params: SCAHIParams) -> torch.Tensor:
    return (SIGMA0 * 2.0 ** ((j.to(DT) + 0.5) / params.bins_per_oct) / params.cell_factor).clamp(min=1.0)


def _border(
    x: torch.Tensor, y: torch.Tensor, tiles: torch.Tensor, width: int, height: int, overlap: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized tile border weights and number of covering tiles."""
    left, top, right, bottom = tiles.T
    x, y = x[:, None], y[:, None]
    inside = (x >= left) & (x <= right) & (y >= top) & (y <= bottom)
    dx, dy = overlap * (right - left), overlap * (bottom - top)

    def ramp(distance: torch.Tensor, span: torch.Tensor) -> torch.Tensor:
        return torch.sin(0.5 * math.pi * (distance / span.clamp(min=1e-6)).clamp(0, 1)).square()

    wx = torch.where(left > 0, ramp(x - left, dx), 1.0) * torch.where(right < width, ramp(right - x, dx), 1.0)
    wy = torch.where(top > 0, ramp(y - top, dy), 1.0) * torch.where(bottom < height, ramp(bottom - y, dy), 1.0)
    weight = torch.where(inside, wx * wy, 0.0)
    return weight / weight.sum(1, keepdim=True).clamp(min=1e-12), inside.sum(1)


def _border_own(
    x: torch.Tensor, y: torch.Tensor, tile: torch.Tensor, tiles: torch.Tensor,
    width: int, height: int, overlap: float,
) -> torch.Tensor:
    if not len(x):
        return x
    step = max(1, BORDER_BUDGET // max(len(tiles), 1))
    weights = []
    for xs, ys, ids in zip(x.split(step), y.split(step), tile.split(step)):
        normalized, _ = _border(xs, ys, tiles, width, height, overlap)
        weights.append(normalized.gather(1, ids[:, None]).squeeze(1))
    return torch.cat(weights)


def _coverage(x: torch.Tensor, y: torch.Tensor, tiles: torch.Tensor) -> torch.Tensor:
    """F2 counts one whole-image level and one tiled level wherever any tile covers."""
    if not len(tiles):
        return torch.ones_like(x)
    left, top, right, bottom = tiles.T
    step = max(1, BORDER_BUDGET // len(tiles))
    extra = [((xs[:, None] >= left) & (xs[:, None] <= right)
              & (ys[:, None] >= top) & (ys[:, None] <= bottom)).any(dim=1)
             for xs, ys in zip(x.split(step), y.split(step))]
    return 1.0 + torch.cat(extra).to(DT)


def _splat(
    x: torch.Tensor, y: torch.Tensor, sb: torch.Tensor, strength: torch.Tensor,
    params: SCAHIParams, bits: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    j0 = torch.floor(sb - 0.5).long()
    fraction = sb - 0.5 - j0
    keys, values = [], []
    for dj, wj in enumerate((1 - fraction, fraction)):
        j = j0 + dj
        g = _cell(j, params)
        fx, fy = x / g - 0.5, y / g - 0.5
        ix, iy = torch.floor(fx).long(), torch.floor(fy).long()
        rx, ry = fx - ix, fy - iy
        for dx, wx in enumerate((1 - rx, rx)):
            for dy, wy in enumerate((1 - ry, ry)):
                keys.append(_key(j, ix + dx, iy + dy, bits))
                values.append(strength * wj * wx * wy)
    keys, values = torch.cat(keys), torch.cat(values)
    valid = keys >= 0
    unique, inverse = torch.unique(keys[valid], sorted=True, return_inverse=True)
    return unique, strength.new_zeros(len(unique)).index_add_(0, inverse, values[valid])


def _peaks(
    keys: torch.Tensor, field: torch.Tensor, j: torch.Tensor, x: torch.Tensor, y: torch.Tensor,
    params: SCAHIParams, bits: int,
) -> torch.Tensor:
    maxima = field >= params.tau_peak
    offsets = torch.arange(-1, 2, device=keys.device)
    for dj in (-1, 0, 1):
        other = j + dj
        g = _cell(other, params)
        ix = torch.floor(x / g).long()[:, None, None] + offsets[None, :, None]
        iy = torch.floor(y / g).long()[:, None, None] + offsets[None, None, :]
        neighbors = _key(other.clamp(min=0)[:, None, None], ix, iy, bits).flatten(1)
        positions = torch.searchsorted(keys, neighbors).clamp(max=len(keys) - 1)
        present = (keys[positions] == neighbors) & (other[:, None] >= 0)
        if dj == 0:
            present[:, 4] = False
        maxima &= (field[:, None] >= torch.where(present, field[positions], -math.inf)).all(dim=1)
    indices = torch.nonzero(maxima).flatten()
    return indices[torch.argsort(field[indices], descending=True, stable=True)[:2 * params.top_k]]


def _members(
    pk_x: torch.Tensor, pk_y: torch.Tensor, pk_j: torch.Tensor, radius: torch.Tensor,
    cx: torch.Tensor, cy: torch.Tensor, pj: torch.Tensor, strength: torch.Tensor,
    boxes: torch.Tensor, iou_cluster: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Find peak members in bounded chunks and cluster by IoU with the strongest."""
    device = cx.device
    has = torch.zeros(len(pk_x), dtype=torch.bool, device=device)
    top = torch.zeros(len(pk_x), dtype=torch.long, device=device)
    peaks = torch.arange(len(pk_x), device=device)
    candidates = torch.arange(len(cx), device=device)
    pairs, members = [], []
    if len(pk_x) * len(cx) <= PAIR_BUDGET:
        blocks = [(peaks, candidates)]
    else:
        bx, by = torch.floor(pk_x / BLOCK).long(), torch.floor(pk_y / BLOCK).long()
        block_ids = (bx - bx.min()) * (int(by.max() - by.min()) + 1) + by - by.min()
        order = torch.argsort(block_ids, stable=True)
        counts = torch.unique_consecutive(block_ids[order], return_counts=True)[1]
        blocks = []
        for block in order.split(counts.tolist()):
            x0, y0 = float(bx[block[0]]) * BLOCK, float(by[block[0]]) * BLOCK
            halo = float(radius[block].max()) + 1.0
            nearby = ((cx >= x0 - halo) & (cx < x0 + BLOCK + halo)
                      & (cy >= y0 - halo) & (cy < y0 + BLOCK + halo))
            blocks.append((block, candidates[nearby]))

    for block, cand in blocks:
        if not len(cand):
            continue
        for chunk in block.split(max(1, PAIR_BUDGET // len(cand))):
            r = radius[chunk, None]
            membership = (((pj[cand] - pk_j[chunk, None]).abs() <= 1)
                          & ((cx[cand] - pk_x[chunk, None]).abs() <= r)
                          & ((cy[cand] - pk_y[chunk, None]).abs() <= r))
            has[chunk] = membership.any(1)
            top[chunk] = cand[torch.where(membership, strength[cand], -math.inf).argmax(1)]
            pi, ni = torch.nonzero(membership, as_tuple=True)
            pi, ni = chunk[pi], cand[ni]
            strongest, other = boxes[top[pi]], boxes[ni]
            intersection = (torch.minimum(strongest[:, 2:], other[:, 2:])
                            - torch.maximum(strongest[:, :2], other[:, :2])).clamp(min=0).prod(1)
            union = ((strongest[:, 2:] - strongest[:, :2]).prod(1)
                     + (other[:, 2:] - other[:, :2]).prod(1) - intersection)
            keep = intersection / union.clamp(min=1e-9) >= iou_cluster
            pairs.append(pi[keep])
            members.append(ni[keep])
    empty = candidates[:0]
    return has, top, torch.cat(pairs) if pairs else empty, torch.cat(members) if members else empty


@torch.no_grad()
def fuse_scahi(
    whole_xyxy: DenseInput, whole_probs: DenseInput, tile_xyxy: DenseInput, tile_probs: DenseInput,
    tile_ids: DenseInput, windows: Sequence[Window], image_shape: tuple[int, int], params: SCAHIParams,
    *, overlap: float = 0.2, nc: int = 10, device: str | torch.device = "cpu",
) -> list[Detection]:
    """Fuse one full-image pass and an optional tiled level with SCAHI F2."""
    height, width = image_shape
    if min(height, width, nc) <= 0 or not 0 <= overlap < 1:
        raise ValueError("Invalid SCAHI image shape, class count or overlap")
    dev = torch.device(device)

    def tensor(values: DenseInput, dtype: torch.dtype = DT) -> torch.Tensor:
        return torch.as_tensor(values, device=dev, dtype=dtype)

    def prepare(xyxy: DenseInput, probabilities: DenseInput) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        boxes, probs = tensor(xyxy).reshape(-1, 4), tensor(probabilities).reshape(-1, nc)
        if len(boxes) != len(probs):
            raise ValueError("Each SCAHI box requires a class probability vector")
        keep = ((probs.amax(1) >= params.tau_splat) & (boxes[:, 2:] > boxes[:, :2]).all(1)
                & torch.isfinite(boxes).all(1) & torch.isfinite(probs).all(1))
        return boxes[keep], probs[keep], keep

    whole, p_whole, _ = prepare(whole_xyxy, whole_probs)
    local, p_local, local_keep = prepare(tile_xyxy, tile_probs)
    ids = tensor(tile_ids, torch.long).reshape(-1)
    tiles = tensor(windows).reshape(-1, 4)
    if len(ids) != len(local_keep) or (len(ids) and not len(tiles)):
        raise ValueError("Each tiled prediction requires a window index")
    if not params.top_k or not (len(whole) or len(local)):
        return []
    ids = ids[local_keep]
    if len(ids) and bool(((ids < 0) | (ids >= len(tiles))).any()):
        raise ValueError("Tiled prediction window index is out of range")

    boxes = torch.cat((whole, local))
    probs = torch.cat((p_whole, p_local))
    cx, cy = ((boxes[:, :2] + boxes[:, 2:]) / 2).T
    widths, heights = (boxes[:, 2:] - boxes[:, :2]).clamp(min=1e-3).T
    lw, lh = widths.log(), heights.log()
    wc = _border_own(cx[len(whole):], cy[len(whole):], ids, tiles, width, height, overlap)
    weight = torch.cat((cx.new_ones(len(whole)), wc))
    passes = torch.cat((ids.new_zeros(len(whole)), ids + 1))
    strength = weight * probs.amax(1)
    sig = torch.sqrt(widths * heights)
    sb = (torch.log2(sig.clamp(min=SIGMA0)) - math.log2(SIGMA0)) * params.bins_per_oct
    bits = 13 if max(width, height) + 2 <= (1 << 13) - 1 else 15
    keys, numerator = _splat(cx, cy, sb, strength, params, bits)
    mask = (1 << bits) - 1
    j, ix, iy = keys >> (2 * bits), (keys >> bits) & mask, keys & mask
    g = _cell(j, params)
    x, y = (ix.to(DT) + 0.5) * g, (iy.to(DT) + 0.5) * g
    coverage = _coverage(x, y, tiles)
    peaks = _peaks(keys, numerator / (coverage + EPS), j, x, y, params, bits)
    if not len(peaks):
        return []

    hw, hh = lw.exp() / 2, lh.exp() / 2
    boxes = torch.stack((cx - hw, cy - hh, cx + hw, cy + hh), dim=1)
    has, top, pi, ni = _members(x[peaks], y[peaks], j[peaks], 1.5 * g[peaks],
                                cx, cy, torch.round(sb - 0.5).long(), strength, boxes, params.iou_cluster)
    seen: set[int] = set()
    keep = []
    for index, (has_member, strongest) in enumerate(zip(has.tolist(), top.tolist())):
        if has_member and strongest not in seen:
            keep.append(index)
            seen.add(strongest)
    if not keep:
        return []

    kp = torch.tensor(keep, device=dev)
    position = torch.full_like(peaks, -1)
    position[kp] = torch.arange(len(kp), device=dev)
    valid = position[pi] >= 0
    pi, ni = position[pi[valid]], ni[valid]
    # Per-class, per-pass maximum prevents dense anchors from double counting evidence.
    n_passes = len(tiles) + 1
    slots, inverse = torch.unique(pi * n_passes + passes[ni], return_inverse=True)
    maxima = probs.new_zeros((len(slots), nc))
    maxima.scatter_reduce_(0, inverse[:, None].expand(-1, nc), weight[ni, None] * probs[ni], reduce="amax")
    score = (probs.new_zeros((len(kp), nc)).index_add_(0, slots // n_passes, maxima)
             / (coverage[peaks[kp], None] + EPS))

    member_weight = strength[ni]
    total = strength.new_zeros(len(kp)).index_add_(0, pi, member_weight)

    def mean(values: torch.Tensor) -> torch.Tensor:
        return strength.new_zeros(len(kp)).index_add_(0, pi, member_weight * values[ni]) / total

    bcx, bcy, bw, bh = mean(cx), mean(cy), mean(lw).exp(), mean(lh).exp()
    left, top_edge = bcx - bw / 2, bcy - bh / 2
    left, right = left.clamp(0, width), (left + bw).clamp(0, width)
    top_edge, bottom = top_edge.clamp(0, height), (top_edge + bh).clamp(0, height)
    scores, classes = torch.sort(score, dim=1, descending=True, stable=True)
    scores, classes = scores[:, :params.classes_per_peak], classes[:, :params.classes_per_peak]
    valid_box = (total > 0) & (right > left) & (bottom > top_edge)
    selected = valid_box[:, None] & (scores > 0)
    peak_rows = torch.nonzero(selected, as_tuple=True)[0]
    rows = torch.stack((left[peak_rows], top_edge[peak_rows], right[peak_rows], bottom[peak_rows],
                        scores[selected], classes[selected].to(DT)), dim=1).cpu().numpy()
    # Match the reference DataFrame's descending default quicksort, including ties.
    order = len(rows) - 1 - np.argsort(rows[::-1, 4], kind="quicksort")[::-1]
    return [dict(xyxy=row[:4].tolist(), confidence=float(row[4]), class_id=int(row[5]))
            for row in rows[order[:params.top_k]]]
