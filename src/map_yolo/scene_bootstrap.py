"""Paired scene bootstrap from stable, per-image COCO matching results."""

from dataclasses import dataclass

import numpy as np


def _area_entries(evaluated, area, max_det=None):
    params = evaluated._paramsEval
    image_ids = np.asarray(params.imgIds)
    areas = list(map(tuple, params.areaRng))
    index = areas.index(tuple(area))
    category_count = len(params.catIds) if params.useCats else 1
    cap = max(params.maxDets) if max_det is None else max_det
    if cap not in params.maxDets:
        raise ValueError("Detection cap must be one of the evaluated COCO maxDets")
    stride = len(image_ids) * len(areas)
    starts = (category * stride + index * len(image_ids) for category in range(category_count))
    return image_ids, cap, [evaluated.evalImgs[start:start + len(image_ids)] for start in starts]


@dataclass(frozen=True)
class APMatches:
    image_ids: np.ndarray
    recall_thresholds: np.ndarray
    gt_counts: np.ndarray
    offsets: np.ndarray
    scores: np.ndarray
    images: np.ndarray
    outcomes: np.ndarray  # [IoU, detection]: 1 TP, -1 FP, 0 ignored

    @classmethod
    def from_eval(cls, evaluated, area, max_det=None):
        image_ids, cap, categories = _area_entries(evaluated, area, max_det)
        iou_count = len(evaluated._paramsEval.iouThrs)
        gt_counts = np.zeros((len(categories), len(image_ids)), dtype=np.int32)
        offsets, scores, images, outcomes = [0], [], [], []
        for category, entries in enumerate(categories):
            cat_scores, cat_images, cat_outcomes = [], [], []
            for image, entry in enumerate(entries):
                if entry is None:
                    continue
                gt_counts[category, image] = np.count_nonzero(entry["gtIgnore"] == 0)
                outcome = np.where(entry["dtIgnore"][:, :cap], 0,
                                   np.where(entry["dtMatches"][:, :cap] > 0, 1, -1)).astype(np.int8)
                kept = np.any(outcome != 0, axis=0)
                cat_scores.append(np.asarray(entry["dtScores"][:cap])[kept])
                cat_images.append(np.full(np.count_nonzero(kept), image, dtype=np.int32))
                cat_outcomes.append(outcome[:, kept])
            if cat_scores:
                score = np.concatenate(cat_scores)
                order = np.argsort(-score, kind="stable")
                scores.append(score[order])
                images.append(np.concatenate(cat_images)[order])
                outcomes.append(np.concatenate(cat_outcomes, axis=1)[:, order])
            offsets.append(sum(map(len, scores)))
        return cls(image_ids, evaluated._paramsEval.recThrs, gt_counts, np.asarray(offsets),
                   np.concatenate(scores) if scores else np.empty(0),
                   np.concatenate(images) if images else np.empty(0, dtype=np.int32),
                   np.concatenate(outcomes, axis=1) if outcomes else np.empty((iou_count, 0), dtype=np.int8))

    def evaluate(self, image_scenes, draws, *, batch_size=64):
        """Return mean AP for every row of scene multiplicities, in bounded batches."""
        image_scenes, draws = _validate_draws(self.image_ids, image_scenes, draws, batch_size)
        totals = np.zeros(len(draws))
        valid_categories = np.zeros(len(draws), dtype=np.int32)
        max_copies = int(draws.max())
        for category, (start, stop) in enumerate(zip(self.offsets[:-1], self.offsets[1:])):
            gt = draws @ _scene_counts(image_scenes, self.gt_counts[category], draws.shape[1])
            valid = gt > 0
            valid_categories += valid
            if not np.any(valid):
                continue
            scores, images = self.scores[start:stop], self.images[start:stop]
            # Reproduce COCO's float comparison (tp / gt >= threshold) even
            # where the product gt * threshold rounds across an integer.
            denom = np.maximum(gt[:, None], 1)
            required = np.ceil(denom * self.recall_thresholds).astype(np.int32)
            required -= (required - 1) / denom >= self.recall_thresholds
            required += required / denom < self.recall_thresholds
            for outcome in self.outcomes[:, start:stop]:
                tps = np.flatnonzero(outcome == 1)
                if not tps.size:
                    continue
                # A suffix of false positives can never raise interpolated precision.
                # Same-score trailing FPs from the last TP's image can occur before
                # the final TP in a duplicated copy of that image.
                end = tps[-1] + 1
                while end < len(scores) and scores[end] == scores[end - 1] and images[end] == images[end - 1]:
                    end += 1
                kept = np.flatnonzero(outcome[:end])
                scenes, tp_columns, explicit, copies = _rank_columns(
                    scores[kept], images[kept], outcome[kept] == 1, image_scenes, max_copies)
                for batch in _batches(len(draws), batch_size):
                    weights = np.take(draws[batch], scenes, axis=1)
                    weights[:, explicit] = weights[:, explicit] > copies
                    cumulative_tp = np.cumsum(np.take(weights, tp_columns, axis=1), axis=1, dtype=np.int32)
                    cumulative_det = np.take(np.cumsum(weights, axis=1, dtype=np.int32), tp_columns, axis=1)
                    precision = cumulative_tp / (cumulative_det + np.spacing(1))
                    reverse = precision[:, ::-1]
                    np.maximum.accumulate(reverse, axis=1, out=reverse)
                    columns = _row_searchsorted(cumulative_tp, required[batch])
                    values = np.take_along_axis(np.pad(precision, ((0, 0), (0, 1))), columns, axis=1)
                    totals[batch] += np.where(valid[batch], values.mean(axis=1), 0)
        denom = valid_categories * self.outcomes.shape[0]
        return np.divide(totals, denom, out=np.full(len(draws), np.nan), where=denom > 0)


def _rank_columns(scores, images, tp, image_scenes, max_copies):
    """Expand mixed TP/FP ties within an image in stable clone order."""
    if max_copies <= 1:
        return image_scenes[images], np.flatnonzero(tp), np.empty(0, dtype=int), np.empty(0, dtype=int)
    starts = np.r_[0, np.flatnonzero((scores[1:] != scores[:-1]) | (images[1:] != images[:-1])) + 1]
    ends = np.r_[starts[1:], len(tp)]
    hits = np.add.reduceat(tp, starts)
    mixed = np.flatnonzero((hits > 0) & (hits < ends - starts))
    if not mixed.size:
        return image_scenes[images], np.flatnonzero(tp), np.empty(0, dtype=int), np.empty(0, dtype=int)
    columns, repeat, first = [], [], 0
    for index in mixed:
        left, right = starts[index], ends[index]
        columns.extend((np.arange(first, left), np.tile(np.arange(left, right), max_copies)))
        repeat.extend((np.full(left - first, -1), np.repeat(np.arange(max_copies), right - left)))
        first = right
    columns.append(np.arange(first, len(tp)))
    repeat.append(np.full(len(tp) - first, -1))
    columns, repeat = np.concatenate(columns), np.concatenate(repeat)
    explicit = np.flatnonzero(repeat >= 0)
    return image_scenes[images[columns]], np.flatnonzero(tp[columns]), explicit, repeat[explicit]


def _row_searchsorted(sorted_rows, query):
    """Vectorized left insertion indices for independent sorted rows."""
    count = sorted_rows.shape[1]
    lo, hi = np.zeros_like(query), np.full_like(query, count)
    padded = np.pad(sorted_rows, ((0, 0), (0, 1)), constant_values=np.iinfo(np.int32).max)
    for _ in range(count.bit_length()):
        mid = (lo + hi) // 2
        right = np.take_along_axis(padded, mid, axis=1) < query
        lo = np.where(right, mid + 1, lo)
        hi = np.where(right, hi, mid)
    return lo


@dataclass(frozen=True)
class IsoFPMatches:
    image_ids: np.ndarray
    gt_counts: np.ndarray
    images: np.ndarray
    tie_ends: np.ndarray
    true_positive: np.ndarray
    false_positive: np.ndarray

    @classmethod
    def from_eval(cls, evaluated, area):
        if len(evaluated._paramsEval.iouThrs) != 1:
            raise ValueError("Iso-FP expects the one-IoU working-point evaluation")
        matches = APMatches.from_eval(evaluated, area)
        order = np.argsort(-matches.scores, kind="stable")
        scores, flags = matches.scores[order], matches.outcomes[0, order]
        ends = np.flatnonzero(np.r_[scores[:-1] != scores[1:], True]) if len(scores) else np.empty(0, dtype=int)
        return cls(matches.image_ids, matches.gt_counts.sum(axis=0), matches.images[order], ends,
                   flags == 1, flags == -1)

    def evaluate(self, image_scenes, draws, *, budget, batch_size=64):
        if not np.isfinite(budget) or budget < 0:
            raise ValueError("FP/image budget must be finite and nonnegative")
        image_scenes, draws = _validate_draws(self.image_ids, image_scenes, draws, batch_size)
        gt = draws @ _scene_counts(image_scenes, self.gt_counts, draws.shape[1])
        image_count = draws @ np.bincount(image_scenes, minlength=draws.shape[1])
        scenes = image_scenes[self.images]
        result = np.full(len(draws), np.nan)
        for batch in _batches(len(draws), batch_size):
            weights = np.take(draws[batch], scenes, axis=1)
            fp = np.take(np.cumsum(weights * self.false_positive, axis=1, dtype=np.int32), self.tie_ends, axis=1)
            tp = np.take(np.cumsum(weights * self.true_positive, axis=1, dtype=np.int32), self.tie_ends, axis=1)
            prefix = np.count_nonzero(fp / image_count[batch, None] <= budget, axis=1)
            hits = np.pad(tp, ((0, 0), (1, 0)))[np.arange(len(prefix)), prefix]
            np.divide(hits, gt[batch], out=result[batch], where=gt[batch] > 0)
        return result


def _scene_counts(image_scenes, counts, scene_count):
    totals = np.zeros(scene_count, dtype=np.int32)
    np.add.at(totals, image_scenes, counts)
    return totals


def _batches(count, size):
    return (slice(first, first + size) for first in range(0, count, size))


def _validate_draws(image_ids, image_scenes, draws, batch_size):
    image_scenes, draws = np.asarray(image_scenes), np.asarray(draws)
    if (image_scenes.shape != image_ids.shape or draws.ndim != 2 or not draws.size or batch_size < 1
            or not np.issubdtype(image_scenes.dtype, np.integer)
            or not np.issubdtype(draws.dtype, np.integer) or not len(image_ids)
            or np.any(image_scenes < 0) or np.any(image_scenes >= draws.shape[1])
            or len(np.unique(image_scenes)) != draws.shape[1]
            or np.any(draws < 0) or np.any(draws.sum(axis=1) == 0)):
        raise ValueError("Expected image-to-scene indices and nonempty scene-count draws")
    return image_scenes, draws.astype(np.int32, copy=False)


def scene_draws(scene_count, *, resamples=2000, seed=42):
    """Row zero is the original cohort. Remaining rows are shared paired draws."""
    if scene_count < 1 or resamples < 1:
        raise ValueError("The scene and bootstrap draw counts must be positive")
    sampled = np.random.default_rng(seed).integers(scene_count, size=(resamples, scene_count))
    counts = np.zeros((resamples + 1, scene_count), dtype=np.int32)
    counts[0] = 1
    np.add.at(counts, (np.arange(1, resamples + 1)[:, None], sampled), 1)
    return counts


def paired_interval(left, right):
    """Percentile CI and doubled inclusive tail probability around zero."""
    left, right = np.asarray(left), np.asarray(right)
    if left.shape != right.shape or left.ndim != 1 or len(left) < 2:
        raise ValueError("Expected paired point estimates followed by matched bootstrap draws")
    difference = left - right
    if not np.isfinite(difference).all():
        raise ValueError("The point estimate and all paired bootstrap draws must be defined")
    draws = difference[1:]
    low, high = np.percentile(draws, (2.5, 97.5))
    p = min(1.0, 2 * min(np.mean(draws <= 0), np.mean(draws >= 0)))
    return dict(point_left=float(left[0]), point_right=float(right[0]), point_difference=float(difference[0]),
                ci_low=float(low), ci_high=float(high), p_value=float(p))
