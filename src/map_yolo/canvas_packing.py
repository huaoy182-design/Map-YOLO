"""Stride-aligned crop mosaics and inverse mapping for CTCF fusion."""

from dataclasses import dataclass
from operator import index

import cv2
import numpy as np


@dataclass(frozen=True)
class CanvasSlot:
    slot_xyxy: tuple[int, int, int, int]
    window_xyxy: tuple[int, int, int, int]
    scale_x: float
    scale_y: float
    window_index: int


def pack_windows_canvas(image, windows, *, tile_px=304, gutter_px=32, fill_value=114):
    """Pack up to four in-bounds pixel windows in row-major order.

    Empty input returns a zero-height, zero-width canvas and an empty layout.
    Any alignment padding is on the bottom and right of the mosaic.
    """
    image = np.asarray(image)
    tile_px, gutter_px = index(tile_px), index(gutter_px)
    windows = tuple(windows)
    count = len(windows)
    if image.ndim not in (2, 3) or not image.size:
        raise ValueError("Expected a nonempty image")
    if count > 4 or tile_px <= 0 or gutter_px < 0:
        raise ValueError("Canvas requires at most four windows, a positive tile and a nonnegative gutter")
    if count == 0:
        return np.empty((0, 0, *image.shape[2:]), dtype=image.dtype), []

    rows, columns = (2 if count > 2 else 1), min(2, count)
    step = tile_px + gutter_px
    used_h, used_w = rows * step - gutter_px, columns * step - gutter_px
    canvas_h, canvas_w = (used_h + 31) // 32 * 32, (used_w + 31) // 32 * 32
    canvas = np.full((canvas_h, canvas_w, *image.shape[2:]), fill_value, dtype=image.dtype)
    height, width = image.shape[:2]
    layout = []
    for window_index, window in enumerate(windows):
        x1, y1, x2, y2 = (index(value) for value in window)
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(f"Window {window_index} must have positive area and be inside the image")
        row, col = divmod(window_index, columns)
        left, top = col * step, row * step
        right, bottom = left + tile_px, top + tile_px
        crop = image[y1:y2, x1:x2]
        if crop.shape[:2] != (tile_px, tile_px):
            interpolation = cv2.INTER_AREA if max(crop.shape[:2]) > tile_px else cv2.INTER_LINEAR
            crop = cv2.resize(crop, (tile_px, tile_px), interpolation=interpolation)
            crop = crop.reshape(tile_px, tile_px, *image.shape[2:])
        canvas[top:bottom, left:right] = crop
        layout.append(CanvasSlot((left, top, right, bottom), (x1, y1, x2, y2),
                                 tile_px / (x2 - x1), tile_px / (y2 - y1), window_index))
    return canvas, layout


def unpack_canvas_detections(dets_canvas, layout, *, gutter_tol_px=4.0):
    """Clip and unmap detections to the original image, grouped by window index.

    A box belongs to the active slot containing its center. It may extend
    through gray padding. A box penetrating another active tile past the
    tolerance on its separating axes is discarded.
    """
    if not np.isfinite(gutter_tol_px) or gutter_tol_px < 0:
        raise ValueError("Gutter tolerance must be finite and nonnegative")
    layout = tuple(layout)
    if sorted(slot.window_index for slot in layout) != list(range(len(layout))):
        raise ValueError("Layout indices must identify each window once")
    local = [[] for _ in layout]
    dets = np.asarray(dets_canvas, dtype=float)
    if dets.ndim != 2 or dets.shape[1] != 6:
        raise ValueError("Canvas detections must have shape (N, 6)")
    if not layout or not len(dets):
        return local
    valid = np.isfinite(dets).all(axis=1) & (dets[:, 2:4] > dets[:, :2]).all(axis=1)
    dets = dets[valid]
    centers = (dets[:, :2] + dets[:, 2:4]) / 2
    for slot in layout:
        bounds = np.asarray(slot.slot_xyxy)
        in_slot = ((centers >= bounds[:2]) & (centers < bounds[2:])).all(axis=1)
        rows = dets[in_slot]
        if not len(rows):
            continue
        keep = np.ones(len(rows), dtype=bool)
        for other in layout:
            if other.window_index == slot.window_index:
                continue
            neighbor = np.asarray(other.slot_xyxy)
            separated = (neighbor[:2] >= bounds[2:]) | (neighbor[2:] <= bounds[:2])
            overlap = np.minimum(rows[:, 2:4], neighbor[2:]) - np.maximum(rows[:, :2], neighbor[:2])
            keep &= ~(overlap > np.where(separated, gutter_tol_px, 0)).all(axis=1)
        rows = rows[keep]
        clipped = np.clip(rows[:, :4], np.tile(bounds[:2], 2), np.tile(bounds[2:], 2))
        window = np.asarray(slot.window_xyxy)
        scale = np.array([slot.scale_x, slot.scale_y] * 2)
        boxes = (clipped - np.tile(bounds[:2], 2)) / scale + np.tile(window[:2], 2)
        boxes = np.clip(boxes, np.tile(window[:2], 2), np.tile(window[2:], 2))
        local[slot.window_index] = [dict(xyxy=box.tolist(), confidence=float(row[4]), class_id=int(row[5]))
                                    for box, row in zip(boxes, rows) if (box[2:] > box[:2]).all()]
    return local
