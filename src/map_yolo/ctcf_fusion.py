"""Coverage- and truncation-aware fusion of cached original-image detections."""

from collections import defaultdict
from dataclasses import dataclass
from math import cos, inf, isfinite, pi

import numpy as np

from .visdrone import effective_scales


@dataclass(frozen=True)
class FusionConfig:
    fuse_iou: float = 0.5
    max_det: int = 500
    protect_base_conf: float = 0.25
    match_conf: float = 0.25
    match_iou: float = 0.5
    reference_size: int = 640
    eta: float = 0.0
    taper_px: float = 0.0
    taper_floor: float = 0.25
    ios_base_conf: float = 0.25
    ios_threshold: float | None = None
    ios_class_agnostic: bool = False
    crop_ios_threshold: float | None = None
    regular_px: float = 24.0
    regular_factor: float = 1.0
    regular_edge_only: bool = False
    protect_match_order: bool = False
    tau_by_budget: dict[int, float] | None = None
    temperature: float = 1.0
    refine_iou: float | None = None
    refine_conf_margin: float = 0.0

    def __post_init__(self):
        for name in ("eta", "taper_floor", "ios_base_conf", "protect_base_conf", "regular_factor"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("fuse_iou", "match_iou", "ios_threshold", "crop_ios_threshold", "refine_iou"):
            value = getattr(self, name)
            if value is not None and not 0 < value <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not isfinite(self.refine_conf_margin):
            raise ValueError("refine_conf_margin must be finite")
        if not 0 < self.match_conf < 1 or self.temperature <= 0:
            raise ValueError("Working confidence must be in (0, 1) and temperature must be positive")
        if self.max_det < 0 or self.reference_size <= 0 or self.taper_px < 0 or self.regular_px <= 0:
            raise ValueError("Invalid detection quota, reference size, taper, or scale threshold")


def internal_cut_edges(window, image_shape):
    """Return the internal edge mask in left, top, right, bottom order."""
    height, width = image_shape
    left, top, right, bottom = window
    return left > 0, top > 0, right < width, bottom < height


def cut_distance(box, window, image_shape):
    """Measure the nearest internal edge in original-image pixels."""
    distances = (box[0] - window[0], box[1] - window[1],
                 window[2] - box[2], window[3] - box[3])
    return min((max(0, d) for d, cut in zip(distances, internal_cut_edges(window, image_shape))
                if cut), default=inf)


def border_taper(distance, taper_px, floor=0.0):
    if distance >= taper_px:
        return 1.0
    return floor + (1 - floor) * (1 - cos(pi * max(0, distance) / taper_px)) / 2


def calibrate_scores(scores, tau, temperature=1.0, match_conf=0.25):
    """Map the budget's crop threshold exactly to the working point."""
    if not (0 < tau < 1 and 0 < match_conf < 1 and temperature > 0):
        raise ValueError("Calibration requires interior probabilities and a positive temperature")
    scores = np.asarray(scores, dtype=float)
    if tau == match_conf and temperature == 1:
        return scores.copy()
    with np.errstate(divide="ignore", over="ignore"):
        logits = np.log(scores) - np.log1p(-scores)
        anchor = np.log(tau / (1 - tau))
        shifted = np.log(match_conf / (1 - match_conf)) + (logits - anchor) / temperature
        calibrated = 1 / (1 + np.exp(-shifted))
    return np.where(scores == tau, match_conf, calibrated)


def upgrade_score(base_score, crop_score, eta):
    high, low = max(base_score, crop_score), min(base_score, crop_score)
    return high + eta * low * (1 - high)


def _areas(boxes):
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def _intersections(a, b):
    width = np.minimum(a[:, None, 2], b[:, 2]) - np.maximum(a[:, None, 0], b[:, 0])
    height = np.minimum(a[:, None, 3], b[:, 3]) - np.maximum(a[:, None, 1], b[:, 1])
    return width.clip(0) * height.clip(0)


def _group_indices(rows):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row["class_id"]].append(i)
    return groups


def _without_base_fragments(boxes, crops, base_boxes, base, config):
    keep = np.ones(len(crops), dtype=bool)
    if config.ios_threshold is None:
        return keep
    reliable = [i for i, row in enumerate(base) if row["confidence"] >= config.ios_base_conf]
    if not reliable:
        return keep
    parents = base_boxes[reliable]
    area = _areas(boxes)[:, None]
    nested = (_intersections(boxes, parents) >= config.ios_threshold * area) & (area < _areas(parents))
    if not config.ios_class_agnostic:
        nested &= (np.array([r["class_id"] for r in crops])[:, None]
                   == [base[i]["class_id"] for i in reliable])
    return ~nested.any(axis=1)


def _deduplicate(boxes, rows, scores, sources, config):
    kept = []
    for group in _group_indices(rows).values():
        ranked = np.asarray(group)[np.argsort(-scores[group], kind="stable")]
        local = boxes[ranked]
        area = _areas(local)
        intersection = _intersections(local, local)
        duplicates = intersection >= config.fuse_iou * (area[:, None] + area - intersection)
        if config.crop_ios_threshold is not None:
            window = sources[ranked]
            duplicates |= ((window[:, None] != window) & (area[:, None] > area)
                           & (intersection >= config.crop_ios_threshold * area))
        suppressed = np.zeros(len(ranked), dtype=bool)
        for j, index in enumerate(ranked):
            if not suppressed[j]:
                kept.append(index)
                suppressed[j + 1:] |= duplicates[j, j + 1:]
    return sorted(kept, key=lambda i: (-scores[i], i))


def _base_matches(crops, crop_boxes, base, base_boxes, config):
    """Prefer an existing working detection, then maximum IoU and base score."""
    matches = {}
    by_class = _group_indices(base)
    for category, group in _group_indices(crops).items():
        indices = by_class.get(category)
        if not indices:
            continue
        indices = sorted(indices, key=lambda i: -base[i]["confidence"])
        boxes = crop_boxes[group]
        originals = base_boxes[indices]
        intersection = _intersections(boxes, originals)
        iou = intersection / (_areas(boxes)[:, None] + _areas(originals) - intersection)
        eligible = iou >= config.fuse_iou
        protected = np.array([base[i]["confidence"] >= config.protect_base_conf for i in indices])
        preferred = eligible & protected
        ranks = np.where(eligible, iou + preferred, -1)
        for position, (i, max_index) in enumerate(zip(group, ranks.argmax(axis=1))):
            if ranks[position, max_index] >= 0:
                matches[i] = indices[max_index]
    return matches


def _expand(boxes, fraction):
    margin = (boxes[:, 2:] - boxes[:, :2]) * fraction
    return np.concatenate((boxes[:, :2] - margin, boxes[:, 2:] + margin), axis=1)


def _refinements(crops, boxes, scores, base, base_boxes, config):
    """Rank eligible geometry by calibrated score, then by overlap with each Scout."""
    crop_classes = _group_indices(crops)
    result = {}
    for category, group in _group_indices(base).items():
        indices = [i for i in group if base[i]["confidence"] >= config.protect_base_conf]
        candidates = crop_classes.get(category)
        if not indices or not candidates:
            continue
        candidate_scores = scores[candidates]
        scout_boxes, crop_boxes = base_boxes[indices], boxes[candidates]
        intersection = _intersections(scout_boxes, crop_boxes)
        union = _areas(scout_boxes)[:, None] + _areas(crop_boxes) - intersection
        iou = intersection / union
        minimum = np.array([base[i]["confidence"] for i in indices]) + config.refine_conf_margin
        eligible = (iou >= config.refine_iou) & (candidate_scores >= minimum[:, None])
        best_scores = np.where(eligible, candidate_scores, -inf).max(axis=1)
        ties = eligible & (candidate_scores == best_scores[:, None])
        best = np.where(ties, iou, -1).argmax(axis=1)
        for position in np.flatnonzero(eligible.any(axis=1)):
            result[indices[position]] = crops[candidates[best[position]]]["xyxy"]
    return result


def _working_score_ceilings(rows, boxes, base, base_boxes, config):
    """Keep potential competitors behind working base boxes in greedy matching."""
    ceilings = np.ones(len(rows))
    if not config.protect_match_order:
        return ceilings
    base_classes = _group_indices(base)
    q = config.match_iou
    # IoU >= q implies GT can extend beyond a prediction by at most
    # (1-q)/q times the prediction's size on either end of each axis.
    extension = (1 - q) / q
    for category, group in _group_indices(rows).items():
        reliable = [i for i in base_classes.get(category, []) if base[i]["confidence"] >= config.match_conf]
        if not reliable:
            continue
        crops, originals = boxes[group], base_boxes[reliable]
        compete = (_intersections(crops, _expand(originals, extension)) >= q * _areas(crops)[:, None])
        compete &= _intersections(_expand(crops, extension), originals) >= q * _areas(originals)
        scores = np.array([base[i]["confidence"] for i in reliable])
        ceilings[group] = np.where(compete, scores - 1e-12, 1.0).min(axis=1)
    return ceilings


def _limit_crop_score(base_score, crop_score, ceiling, eta):
    """Invert the upgrade formula for the largest crop score under a ceiling."""
    if upgrade_score(base_score, crop_score, eta) <= ceiling:
        return crop_score
    if ceiling <= base_score:
        return 0.0
    if ceiling >= upgrade_score(base_score, base_score, eta):
        weight = eta * base_score
        return (ceiling - weight) / (1 - weight)
    return (ceiling - base_score) / (eta * (1 - base_score))


def fuse_ctcf(base, local, windows, image_shape, *, budget, config=FusionConfig()):
    """Fuse raw crops from a requested window prefix without changing the inputs."""
    if len(local) != len(windows) or budget < 0:
        raise ValueError("Crop predictions must align with windows and budget must be nonnegative")
    base = list(base)
    crops, sources, distances = [], [], []
    use_edges = config.taper_px > 0
    for source, (window, detections) in enumerate(zip(windows[:budget], local[:budget])):
        crops.extend(detections)
        sources.extend([source] * len(detections))
        if use_edges:
            distances.extend(cut_distance(row["xyxy"], window, image_shape) for row in detections)
    if not crops:
        return sorted(base, key=lambda row: -row["confidence"])[:config.max_det]

    boxes = np.array([r["xyxy"] for r in crops], dtype=float)
    base_boxes = np.array([r["xyxy"] for r in base], dtype=float).reshape(-1, 4)
    sources = np.asarray(sources)
    scores = np.array([r["confidence"] for r in crops], dtype=float)
    if config.tau_by_budget is not None:
        scores = calibrate_scores(scores, config.tau_by_budget[budget], config.temperature, config.match_conf)
    if use_edges:
        scores *= [border_taper(d, config.taper_px, config.taper_floor) for d in distances]
    keep = _without_base_fragments(boxes, crops, base_boxes, base, config)
    if config.regular_factor < 1:
        h, w = image_shape
        sx, sy = effective_scales(w, h, config.reference_size)
        regular = _areas(boxes) * sx * sy >= config.regular_px ** 2
        if config.regular_edge_only and use_edges:
            regular &= np.asarray(distances) < config.taper_px
        elif config.regular_edge_only:
            regular[:] = False
        if config.regular_factor == 0:
            keep &= ~regular
        else:
            scores[regular] *= config.regular_factor

    crops = [row for row, accepted in zip(crops, keep) if accepted]
    boxes, scores, sources = boxes[keep], scores[keep], sources[keep]
    # Use all surviving candidates for geometry ranking, including tied boxes
    # that crop NMS would suppress before it can see their IoU with the Scout.
    refinements = (_refinements(crops, boxes, scores, base, base_boxes, config)
                   if config.refine_iou is not None else {})
    accepted = np.asarray(_deduplicate(boxes, crops, scores, sources, config), dtype=int)
    crops = [crops[i] for i in accepted]
    boxes, scores = boxes[accepted], scores[accepted]
    matches = _base_matches(crops, boxes, base, base_boxes, config)
    crop_ceilings = _working_score_ceilings(crops, boxes, base, base_boxes, config)
    base_ceilings = _working_score_ceilings(base, base_boxes, base, base_boxes, config)

    additions = []
    upgraded = set()
    for i, (row, score) in enumerate(zip(crops, scores)):
        index = matches.get(i)
        if index is None:
            additions.append(dict(row, confidence=float(min(score, crop_ceilings[i]))))
            continue
        original = base[index]
        old_score = original["confidence"]
        if old_score >= config.protect_base_conf or index in upgraded:
            continue
        ceiling = min(crop_ceilings[i], base_ceilings[index])
        score = _limit_crop_score(old_score, score, ceiling, config.eta)
        new_score = upgrade_score(old_score, score, config.eta)
        best_box = row if score > old_score else original
        base[index] = dict(best_box, confidence=float(new_score))
        upgraded.add(index)
    for index, xyxy in refinements.items():
        base[index] = dict(base[index], xyxy=xyxy)
    return sorted(base + additions, key=lambda row: -row["confidence"])[:config.max_det]
