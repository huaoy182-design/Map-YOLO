"""CPU-only checks for the revision metrics and controlled benchmark wiring."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_revision_experiments as revision
from benchmark_controlled_fusion_and_testdev import iso_fp_tiny_recall
from map_yolo.scale_metrics import COCO_IOUS
from map_yolo.scene_bootstrap import APMatches, IsoFPMatches, paired_interval, scene_draws


def _fixture():
    small, big = [10, 10, 8, 8], [50, 50, 40, 40]
    miss, shifted = [90, 90, 8, 8], [12, 10, 8, 8]
    return {
        3: ([(1, small, 0), (1, big, 0)], [(1, miss, 0.8), (1, small, 0.8), (1, big, 0.6)]),
        9: ([(1, small, 0)], [(1, shifted, 0.8), (1, miss, 0.7)]),
        14: ([(1, small, 0), (1, miss, 1)], [(1, small, 0.8), (1, miss, 0.8), (1, shifted, 0.8)]),
        20: ([(2, small, 0)], [(2, miss, 0.8), (2, small, 0.5)]),
        38: ([], [(1, miss, 0.4)]),
        51: ([(1, small, 0)], []),
    }


IMAGE_SCENES = np.asarray([0, 0, 1, 2, 2, 1])


def _coco_evaluate(draw, *, iou=COCO_IOUS, max_dets=(1, 4), altered=False, accumulate=True):
    images, annotation, predictions = [], [], []
    for (identity, (targets, detections)), scene in zip(sorted(_fixture().items()), IMAGE_SCENES):
        for _ in range(draw[scene]):
            # Equivalent to stable-sorting original image IDs, then each copy's
            # detections. Clone IDs are unique as required by COCOeval.
            clone = len(images) + 1
            images.append(dict(id=clone, file_name=str(identity), width=128, height=128))
            for category, box, crowd in targets:
                annotation.append(dict(id=len(annotation) + 1, image_id=clone, category_id=category,
                                       bbox=box, area=box[2] * box[3], iscrowd=crowd))
            for category, box, score in detections:
                if altered and identity == 9 and score == 0.8:
                    box = [10, 10, 8, 8]
                predictions.append(dict(image_id=clone, category_id=category, bbox=box, score=score))
    truth = COCO()
    truth.dataset = dict(images=images, annotations=annotation, categories=[{"id": 1}, {"id": 2}, {"id": 3}])
    with redirect_stdout(StringIO()):
        truth.createIndex()
        detected = truth.loadRes(predictions)
        evaluator = COCOeval(truth, detected, "bbox")
        evaluator.params.areaRng = revision.RANGES[:2]
        evaluator.params.areaRngLbl = ["all", "tiny"]
        evaluator.params.iouThrs = np.asarray(iou)
        evaluator.params.maxDets = list(max_dets)
        evaluator.evaluate()
        if accumulate:
            evaluator.accumulate()
    return evaluator


class SceneBootstrapTest(unittest.TestCase):
    def test_vectorized_ap_matches_coco_accumulate_with_exact_ties_and_repetition(self):
        draws = np.array([[1, 1, 1], [3, 0, 0], [0, 2, 1], [0, 1, 2], [1, 0, 2], [0, 3, 0]])
        source = _coco_evaluate(draws[0])
        for index, cap in enumerate(source.params.maxDets):
            matches = APMatches.from_eval(source, revision.RANGES[1], cap)
            result = matches.evaluate(IMAGE_SCENES, draws, batch_size=2)
            expected = []
            for draw in draws:
                replay = _coco_evaluate(draw)
                precision = replay.eval["precision"][:, :, :, 1, index]
                expected.append(precision[precision >= 0].mean())
            np.testing.assert_allclose(result, expected, rtol=0, atol=1e-10)

    def test_iso_fp_matches_full_tie_sweep_at_each_resampled_image_count(self):
        draws = np.array([[1, 1, 1], [3, 0, 0], [0, 2, 1], [0, 1, 2], [1, 0, 2]])
        source = _coco_evaluate(draws[0], iou=(0.5,), max_dets=(4,), accumulate=False)
        matches = IsoFPMatches.from_eval(source, revision.RANGES[1])
        for budget in (0.0, 0.4, 0.5, 1.0):
            metrics = [iso_fp_tiny_recall(
                _coco_evaluate(draw, iou=(0.5,), max_dets=(4,), accumulate=False),
                ref_tiny_fp=budget, ref_all_fp=0, tiny_budgets=(), all_budgets=(),
            )["tiny_recall_at_tiny_fp_ref"] for draw in draws]
            np.testing.assert_array_equal(matches.evaluate(IMAGE_SCENES, draws, budget=budget), metrics)

    def test_paired_bootstrap_is_reproducible_with_seed_42(self):
        first = scene_draws(3, seed=42)
        second = scene_draws(3, seed=42)
        self.assertEqual(first.shape, (2001, 3))
        np.testing.assert_array_equal(first, second)
        np.testing.assert_array_equal(first.sum(axis=1), 3)
        np.testing.assert_array_equal(first[0], 1)
        self.assertTrue(np.any(first[1:] > 1))
        self.assertFalse(np.array_equal(first, scene_draws(3, seed=43)))
        left, right = (APMatches.from_eval(_coco_evaluate(first[0], altered=changed), revision.RANGES[1])
                       for changed in (True, False))
        one = paired_interval(left.evaluate(IMAGE_SCENES, first), right.evaluate(IMAGE_SCENES, first))
        two = paired_interval(left.evaluate(IMAGE_SCENES, second), right.evaluate(IMAGE_SCENES, second))
        self.assertEqual(one, two)
        self.assertGreater(one["point_difference"], 0)
        self.assertEqual(one["ci_low"], 0)
        null = paired_interval(right.evaluate(IMAGE_SCENES, first), right.evaluate(IMAGE_SCENES, first))
        self.assertEqual((null["point_difference"], null["ci_low"], null["ci_high"], null["p_value"]), (0, 0, 0, 1))


class RevisionProtocolTest(unittest.TestCase):
    def test_clean_selection_uses_only_eligible_joint_routes(self):
        trials = [dict(refine_iou=iou, refine_conf_margin=0.0, mean_tiny_ap50_95=ap, eligible=eligible)
                  for iou, ap, eligible in ((0.55, 0.5, False), (0.65, 0.4, True), (0.75, 0.39, True))]
        self.assertIs(revision._select_refinement(trials), trials[1])
        self.assertIsNone(revision._select_refinement(trials[:1]))

    def test_cli_dispatches_all_stages_in_order(self):
        from unittest.mock import MagicMock, Mock

        names = revision.STAGES[:-1]
        called = Mock()
        with patch.object(sys, "argv", ["run_revision_experiments.py"]), \
                patch.object(revision, "OUT", MagicMock()), \
                patch.object(revision, "Revision", return_value=called), \
                patch.multiple(revision, **{name: getattr(called, name) for name in names}):
            revision.main()
        self.assertEqual([entry[0] for entry in called.method_calls], list(names))
