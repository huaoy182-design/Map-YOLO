"""Crop selection from the decoded one-to-many Scout head and image residuals."""

from dataclasses import dataclass
from operator import index

import cv2
import numpy as np

from .multires_sampling import select_windows


P3_STRIDE = 8


@dataclass(frozen=True)
class P3Geometry:
    padding: tuple[int, int, int, int]  # top, bottom, left, right in input pixels
    content_shape: tuple[int, int]  # rounded resized height and width
    rows: slice
    columns: slice


def _shape_hw(shape):
    h, w = (index(value) for value in shape[:2])
    if min(h, w) <= 0:
        raise ValueError("Image dimensions must be positive")
    return h, w


def _content_slice(pad, length, input_length):
    centers = (np.arange(input_length // P3_STRIDE) + 0.5) * P3_STRIDE
    start, stop = centers.searchsorted([pad, pad + length])
    if start == stop:
        # Very thin resized content can lie between two P3 anchor centers.
        start = int(np.argmin(abs(centers - (pad + length / 2))))
        stop = start + 1
    return slice(int(start), int(stop))


def _p3_geometry(image_shape, input_shape):
    h, w = _shape_hw(image_shape)
    hin, win = _shape_hw(input_shape)
    if hin % 32 or win % 32:
        raise ValueError("The one-to-many head expects a stride-32 LetterBox input")
    gain = min(hin / h, win / w)
    ch, cw = max(1, round(h * gain)), max(1, round(w * gain))
    dh, dw = hin - ch, win - cw
    if not (0 <= dh < 32 and 0 <= dw < 32):
        raise ValueError("Input geometry does not match auto stride-32 LetterBox")
    top, left = round(dh / 2 - 0.1), round(dw / 2 - 0.1)
    return P3Geometry((top, dh - top, left, dw - left), (ch, cw),
                      _content_slice(top, ch, hin), _content_slice(left, cw, win))


def extract_p3_probs(raw, prepared, *, nc=None):
    """Return the cropped (nc, h3, w3) P3 probabilities and their exact geometry.

    ``prepared`` follows Stage1Detector.prepare. Anchor centers follow the
    head's row-major, half-stride offset. Only the valid P3 block is copied
    to the host when ``raw`` is a torch tensor.
    """
    tensor_shape = tuple(prepared.tensor.shape)
    hin, win = _shape_hw(tensor_shape[-2:])
    if tensor_shape != (1, 3, hin, win) or (hin, win) != tuple(prepared.input_shape):
        raise ValueError("Prepared tensor must have shape (1, 3, H_in, W_in)")
    geometry = _p3_geometry(prepared.shape, (hin, win))
    n_p3 = (hin // 8) * (win // 8)
    anchors = n_p3 + (hin // 16) * (win // 16) + (hin // 32) * (win // 32)
    if (raw.ndim != 3 or raw.shape[0] != 1 or raw.shape[1] <= 4 or raw.shape[2] != anchors
            or (nc is not None and raw.shape[1] != 4 + nc)):
        raise ValueError(f"Expected one-to-many raw output (1, 4 + nc, {anchors}), got {tuple(raw.shape)}")
    probs = raw[0, 4:, :n_p3].reshape(-1, hin // 8, win // 8)
    probs = probs[:, geometry.rows, geometry.columns]
    if hasattr(probs, "detach"):
        probs = probs.detach().cpu().float().numpy()
    return np.asarray(probs, dtype=np.float32), geometry


def p3_heatmaps(probs, geometry):
    """Return objectness union and maximum-class maps on an original-image grid.

    Sampling at the centers of a uniform content grid accounts for padding
    that cuts through a P3 cell and for the rounded LetterBox scales.
    """
    probs = np.asarray(probs, dtype=np.float32)
    if (probs.ndim != 3 or not probs.size or not np.isfinite(probs).all()
            or probs.min() < 0 or probs.max() > 1):
        raise ValueError("Expected finite P3 class probabilities in [0, 1]")
    p_obj = (1 - np.prod(1 - probs.astype(np.float64), axis=0)).astype(np.float32)
    p_max = probs.max(axis=0)
    rh, rw = p_obj.shape
    top, _, left, _ = geometry.padding
    ch, cw = geometry.content_shape
    offset_y = top - geometry.rows.start * P3_STRIDE
    offset_x = left - geometry.columns.start * P3_STRIDE
    if (offset_y, offset_x, ch, cw) == (0, 0, rh * P3_STRIDE, rw * P3_STRIDE):
        return p_obj, p_max
    x = (offset_x + (np.arange(rw, dtype=np.float32) + 0.5) * (cw / rw)) / P3_STRIDE - 0.5
    y = (offset_y + (np.arange(rh, dtype=np.float32) + 0.5) * (ch / rh)) / P3_STRIDE - 0.5
    map_x, map_y = np.meshgrid(x, y)
    aligned = cv2.remap(np.stack((p_obj, p_max), axis=-1), map_x, map_y,
                        cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return aligned[..., 0], aligned[..., 1]


def _score_map(score):
    score = np.asarray(score, dtype=np.float32)
    if score.ndim != 2 or not score.size or not np.isfinite(score).all() or score.min() < 0:
        raise ValueError("Expected a finite, nonnegative 2D score map")
    return score


def _normalize(score):
    peak = score.max()
    return score / peak if peak else score.copy()


def _deposit_suspects(score, regions, image_shape, weight, reliable_conf):
    h, w = _shape_hw(image_shape)
    rh, rw = score.shape
    for region in regions:
        conf = region["confidence"]
        if region["ref_side"] >= 24 or not 0.02 <= conf < reliable_conf:
            continue
        x1, y1, x2, y2 = region["xyxy"]
        left, top = max(0, int(np.floor(x1 * rw / w))), max(0, int(np.floor(y1 * rh / h)))
        right, bottom = min(rw, int(np.ceil(x2 * rw / w))), min(rh, int(np.ceil(y2 * rh / h)))
        if right > left and bottom > top:
            score[top:bottom, left:right] += weight * conf


def _box_occupancy(boxes, image_shape, grid_shape, shrink):
    """Integrate the union of the legacy pixel-rounded boxes over each grid cell."""
    h, w = _shape_hw(image_shape)
    rh, rw = grid_shape
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.shape == (0,):
        boxes = boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4 or not np.isfinite(boxes).all():
        raise ValueError("Reliable boxes must be a finite (M, 4) array")
    if not 0 <= shrink <= 0.5:
        raise ValueError("Reliable box shrink must be in [0, 0.5]")

    lo, hi = boxes[:, :2], boxes[:, 2:]
    delta = (hi - lo) * shrink
    start, end = lo + delta, hi - delta
    valid = (end > start).all(axis=1)
    bounds = (w, h)
    # Match draw_mask's floor/ceil envelope before projecting to the small grid.
    start = np.floor(start).clip(0, bounds)
    end = np.ceil(end).clip(0, bounds)
    valid &= (end > start).all(axis=1)
    if not valid.any():
        return np.zeros((rh, rw), dtype=np.float32)
    gain = np.array((rw, rh), dtype=np.float64) / bounds
    x0, y0 = (start[valid] * gain).T
    x1, y1 = (end[valid] * gain).T
    # Keep the far image boundary exact even when the scale rounds up by an ulp.
    x1, y1 = x1.clip(0, rw), y1.clip(0, rh)
    cols, rows = np.arange(rw + 1), np.arange(rh + 1)
    if len(x0) > 1:
        left, right = np.triu_indices(len(x0), k=1)
        overlap = ((x0[left] < x1[right]) & (x0[right] < x1[left])
                   & (y0[left] < y1[right]) & (y0[right] < y1[left]))
        if overlap.any():
            # Grid lines and box edges partition the union into tiles. A
            # difference array counts covering boxes without counting them twice.
            x = np.unique(np.concatenate((cols, x0, x1)))
            y = np.unique(np.concatenate((rows, y0, y1)))
            a, c = x.searchsorted(x0), x.searchsorted(x1)
            b, d = y.searchsorted(y0), y.searchsorted(y1)
            counts = np.zeros((len(y), len(x)), dtype=np.int32)
            np.add.at(counts, (np.r_[b, d, b, d], np.r_[a, c, c, a]),
                      np.repeat((1, 1, -1, -1), len(a)))
            counts.cumsum(axis=0, dtype=counts.dtype, out=counts)
            counts.cumsum(axis=1, dtype=counts.dtype, out=counts)
            area = (counts[:-1, :-1] > 0) * np.diff(y)[:, None] * np.diff(x)
            by_column = np.add.reduceat(area, x.searchsorted(cols[:-1]), axis=1)
            return np.add.reduceat(by_column, y.searchsorted(rows[:-1]), axis=0).astype(np.float32)

    dx = (np.minimum(x1[:, None], cols[1:]) - np.maximum(x0[:, None], cols[:-1])).clip(0, 1)
    dy = (np.minimum(y1[:, None], rows[1:]) - np.maximum(y0[:, None], rows[:-1])).clip(0, 1)
    return (dy.T @ dx).astype(np.float32)


def build_prior(p_obj=None, *, residual=None, alpha_res=0.0, gamma=0.5, reliable_mask=None,
                mask_suppress=0.5, suspect_regions=(), suspect_weight=0.0, reliable_conf=0.375,
                image_shape=None, reliable_boxes=None, shrink=0.1):
    """Blend independently peak-normalized priors, then suppress reliable coverage.

    Intermediate mixtures use the P3 grid. Endpoints only use their active
    input. Optional box deposits use Stage-1 suspect rows in original pixels.
    Reliable boxes use original-image xyxy coordinates and require image_shape.
    Supply either reliable_boxes or a precomputed reliable_mask for suppression.
    """
    if (not 0 <= alpha_res <= 1 or not 0 <= mask_suppress <= 1 or not 0 <= reliable_conf <= 1
            or not np.isfinite(gamma) or gamma <= 0 or not np.isfinite(suspect_weight) or suspect_weight < 0):
        raise ValueError("Invalid prior weights, suppression, or gamma")
    if alpha_res < 1:
        semantic = np.power(_score_map(p_obj), gamma)
        if suspect_weight and suspect_regions:
            if image_shape is None:
                raise ValueError("Suspect deposits require the original image shape")
            _deposit_suspects(semantic, suspect_regions, image_shape, suspect_weight, reliable_conf)
        score = _normalize(semantic)
    if alpha_res > 0:
        residual = _score_map(residual)
        if alpha_res == 1:
            score = _normalize(residual)
        else:
            rh, rw = score.shape
            aligned = cv2.resize(residual, (rw, rh), interpolation=cv2.INTER_AREA)
            score = (1 - alpha_res) * score + alpha_res * _normalize(aligned)
    if mask_suppress and reliable_boxes is not None:
        if reliable_mask is not None or image_shape is None:
            raise ValueError("Reliable box suppression requires image_shape and a single suppression source")
        occupancy = _box_occupancy(reliable_boxes, image_shape, score.shape, shrink)
        score *= 1 - mask_suppress * occupancy.clip(0, 1)
    elif reliable_mask is not None and mask_suppress:
        mask = np.asarray(reliable_mask, dtype=np.float32)
        if mask.ndim != 2 or not mask.size or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
            raise ValueError("Reliable mask must be a nonempty 2D array in [0, 1]")
        rh, rw = score.shape
        occupancy = cv2.resize(mask, (rw, rh), interpolation=cv2.INTER_AREA)
        score *= 1 - mask_suppress * occupancy.clip(0, 1)
    return score


def _candidate_axis(length, cells, span, stride):
    last = length - span
    # Include the far edge even when the stride does not land on it.
    starts = np.rint(np.arange(0, cells, stride, dtype=float) * length / cells).astype(np.int64)
    starts = np.unique(np.append(starts[starts < last], last))
    centers = (np.arange(cells) + 0.5) * length / cells
    return starts, centers.searchsorted(starts), centers.searchsorted(starts + span)


def select_cluster_windows(score, image_shape, *, limit, side, suppress_iou=0.35, decay_factor=0.05,
                           grid_stride=1, method="cluster", cell=24):
    """Greedily cover cell-center mass with fixed-side, in-bounds image windows.

    Each covered cell's next contribution is multiplied by ``decay_factor``.
    ``method='peak'`` uses the repository's legacy grid-peak control.
    Ties in cluster mode favor the topmost and then leftmost candidate.
    """
    score = _score_map(score)
    h, w = _shape_hw(image_shape)
    limit, side, grid_stride, cell = (index(v) for v in (limit, side, grid_stride, cell))
    if (limit < 0 or min(side, grid_stride, cell) <= 0 or not 0 <= suppress_iou <= 1
            or not 0 <= decay_factor <= 1):
        raise ValueError("Invalid window budget, side, stride, IoU, or decay")
    if method == "peak":
        return select_windows(score, (h, w), limit=limit, side=side, cell=cell, suppress_iou=suppress_iou)[0]
    if method != "cluster":
        raise ValueError(f"Unknown selector: {method}")
    rh, rw = score.shape
    height, width = min(side, h), min(side, w)
    ys, y0, y1 = _candidate_axis(h, rh, height, grid_stride)
    xs, x0, x1 = _candidate_axis(w, rw, width, grid_stride)
    available = np.ones((ys.size, xs.size), dtype=bool)
    remaining = score.copy()
    area = width * height
    selected = []
    for _ in range(limit):
        integral = cv2.integral(remaining, sdepth=cv2.CV_64F)
        mass = (integral[np.ix_(y1, x1)] - integral[np.ix_(y0, x1)]
                - integral[np.ix_(y1, x0)] + integral[np.ix_(y0, x0)])
        mass[~available] = -np.inf
        iy, ix = np.unravel_index(mass.argmax(), mass.shape)
        # Four prefix sums can leave a roundoff residual in an empty window.
        if mass[iy, ix] <= 4 * np.spacing(integral[-1, -1]):
            break
        x, y = int(xs[ix]), int(ys[iy])
        selected.append((x, y, x + width, y + height))
        remaining[y0[iy]:y1[iy], x0[ix]:x1[ix]] *= decay_factor
        overlap = np.maximum(0, height - abs(ys - y))[:, None] * np.maximum(0, width - abs(xs - x))
        available &= overlap / (2 * area - overlap) <= suppress_iou
        available[iy, ix] = False
    return selected
