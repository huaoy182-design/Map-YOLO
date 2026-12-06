"""Same-backbone algorithmic controls for external aerial small-object detection mechanisms.

Provides clean, deterministic implementations of:
1. Box-Cluster Selector (ClusDet / Focus-and-Detect style): clusters decoded Scout boxes.
2. Density-Map Connected-Component Selector (DMNet style): Gaussian density map of Scout boxes.
3. Incomplete Box Suppression (Focus-and-Detect IBS style): hard internal-edge truncation filter + NMS.
"""

from __future__ import annotations

import cv2
import numpy as np

from .ctcf_fusion import cut_distance


def _clip_window(cx: float, cy: float, side: int, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    h, w = int(shape[0]), int(shape[1])
    win_w, win_h = min(side, w), min(side, h)
    x1 = int(np.clip(round(cx - win_w / 2.0), 0, max(0, w - win_w)))
    y1 = int(np.clip(round(cy - win_h / 2.0), 0, max(0, h - win_h)))
    return (x1, y1, x1 + win_w, y1 + win_h)


def _window_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter <= 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter) / float(area_a + area_b - inter)


def select_box_cluster_windows(
    scout_rows,
    image_shape: tuple[int, int],
    *,
    limit: int = 4,
    side: int = 320,
    min_conf: float = 0.05,
    suppress_iou: float = 0.35,
):
    """ClusDet / Focus-and-Detect style box-driven clustering selector.

    Greedily places fixed-size crop windows centered on the densest remaining cluster
    of decoded Scout boxes (weighted by confidence), then removes covered boxes.
    """
    pts = []
    weights = []
    for row in scout_rows:
        conf = float(row["confidence"])
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = row["xyxy"]
        pts.append(((x1 + x2) * 0.5, (y1 + y2) * 0.5))
        weights.append(conf)
    if not pts:
        return []

    pts_arr = np.asarray(pts, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    active = np.ones(len(pts_arr), dtype=bool)
    selected = []
    for _ in range(limit):
        if not active.any():
            break
        idxs = np.flatnonzero(active)
        best_score = -1.0
        best_win = None
        best_inside = None
        for idx in idxs:
            win = _clip_window(pts_arr[idx, 0], pts_arr[idx, 1], side, image_shape)
            if any(_window_iou(win, prev) > suppress_iou for prev in selected):
                continue
            inside = (
                active
                & (pts_arr[:, 0] >= win[0]) & (pts_arr[:, 0] <= win[2])
                & (pts_arr[:, 1] >= win[1]) & (pts_arr[:, 1] <= win[3])
            )
            score = float(w_arr[inside].sum())
            if score > best_score:
                best_score = score
                best_win = win
                best_inside = inside
        if best_win is None or best_score <= 0.0:
            break
        # Recenter window on weighted centroid of covered boxes
        cx = float((pts_arr[best_inside, 0] * w_arr[best_inside]).sum() / best_score)
        cy = float((pts_arr[best_inside, 1] * w_arr[best_inside]).sum() / best_score)
        refined = _clip_window(cx, cy, side, image_shape)
        if not any(_window_iou(refined, prev) > suppress_iou for prev in selected):
            best_win = refined
        selected.append(best_win)
        active &= ~(
            (pts_arr[:, 0] >= best_win[0]) & (pts_arr[:, 0] <= best_win[2])
            & (pts_arr[:, 1] >= best_win[1]) & (pts_arr[:, 1] <= best_win[3])
        )
    return selected


def select_density_cc_windows(
    scout_rows,
    image_shape: tuple[int, int],
    *,
    limit: int = 4,
    side: int = 320,
    min_conf: float = 0.02,
    grid_stride: int = 8,
    suppress_iou: float = 0.35,
):
    """DMNet-style Gaussian density map + connected-component region selector."""
    h, w = int(image_shape[0]), int(image_shape[1])
    gh, gw = max(8, h // grid_stride), max(8, w // grid_stride)
    density = np.zeros((gh, gw), dtype=np.float32)
    for row in scout_rows:
        conf = float(row["confidence"])
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = row["xyxy"]
        gx = int(np.clip(((x1 + x2) * 0.5) * gw / w, 0, gw - 1))
        gy = int(np.clip(((y1 + y2) * 0.5) * gh / h, 0, gh - 1))
        density[gy, gx] += conf
    if float(density.max()) <= 0.0:
        return []

    density = cv2.GaussianBlur(density, (0, 0), sigmaX=3.0, sigmaY=3.0)
    thresh = max(float(density.mean()) + 0.5 * float(density.std()), 1e-6)
    binary = (density >= thresh).astype(np.uint8)
    n_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

    components = []
    for cid in range(1, n_labels):
        mass = float(density[labels == cid].sum())
        cx = float(centroids[cid][0]) * w / gw
        cy = float(centroids[cid][1]) * h / gh
        components.append((mass, cx, cy))
    components.sort(key=lambda item: -item[0])

    selected = []
    for _, cx, cy in components:
        if len(selected) >= limit:
            break
        win = _clip_window(cx, cy, side, image_shape)
        if any(_window_iou(win, prev) > suppress_iou for prev in selected):
            continue
        selected.append(win)
    return selected


def fuse_ibs_nms(
    base_rows,
    local_lists,
    windows,
    image_shape: tuple[int, int],
    *,
    border_px: float = 8.0,
    iou_thr: float = 0.50,
    max_det: int = 500,
):
    """Focus-and-Detect Incomplete Box Suppression (IBS) + class-wise NMS fusion control.

    Hard-discards crop detections within `border_px` of any internal crop cut edge
    (preserving boxes on true outer image boundaries), then merges with Scout via NMS.
    """
    filtered_local = []
    for window, dets in zip(windows, local_lists):
        kept = [
            row for row in dets
            if cut_distance(row["xyxy"], window, image_shape) >= border_px
        ]
        filtered_local.append(kept)

    combined = list(base_rows)
    for dets in filtered_local:
        combined.extend(dets)
    if not combined:
        return []

    combined.sort(key=lambda r: -float(r["confidence"]))
    by_cls = {}
    for row in combined:
        by_cls.setdefault(row["class_id"], []).append(row)

    kept_all = []
    for cls_rows in by_cls.values():
        boxes = np.array([r["xyxy"] for r in cls_rows], dtype=np.float64)
        areas = np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
        suppressed = np.zeros(len(cls_rows), dtype=bool)
        for i in range(len(cls_rows)):
            if suppressed[i]:
                continue
            kept_all.append(cls_rows[i])
            if i + 1 >= len(cls_rows):
                break
            rem = np.arange(i + 1, len(cls_rows))
            rem = rem[~suppressed[rem]]
            if not rem.size:
                break
            ix1 = np.maximum(boxes[i, 0], boxes[rem, 0])
            iy1 = np.maximum(boxes[i, 1], boxes[rem, 1])
            ix2 = np.minimum(boxes[i, 2], boxes[rem, 2])
            iy2 = np.minimum(boxes[i, 3], boxes[rem, 3])
            inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
            union = areas[i] + areas[rem] - inter
            iou = inter / np.maximum(union, 1e-12)
            suppressed[rem[iou >= iou_thr]] = True

    kept_all.sort(key=lambda r: -float(r["confidence"]))
    return kept_all[:max_det]
