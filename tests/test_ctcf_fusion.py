"""Behavioral tests for cached multi-window fusion."""

from dataclasses import replace
import pickle
from math import inf
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from map_yolo.ctcf_fusion import (
    FusionConfig,
    border_taper,
    calibrate_scores,
    cut_distance,
    fuse_ctcf,
    internal_cut_edges,
    upgrade_score,
)
from map_yolo.dual_branch import fuse_preserving


def detection(box, confidence, category=0):
    return dict(xyxy=list(box), confidence=confidence, class_id=category)


class CTCFFusionTest(unittest.TestCase):
    shape = (640, 640)
    window = (0, 0, 320, 320)

    def fuse(self, base, crops, config=FusionConfig()):
        return fuse_ctcf(base, [crops], [self.window], self.shape, budget=2, config=config)

    def test_cut_distance_excludes_outer_edges(self):
        window = (0, 20, 320, 640)
        self.assertEqual(internal_cut_edges(window, self.shape), (False, True, True, False))
        self.assertEqual(cut_distance((0, 590, 12, 640), window, self.shape), 308)
        self.assertEqual(cut_distance((314, 28, 320, 40), window, self.shape), 0)
        self.assertEqual(cut_distance((10, 25, 20, 40), window, self.shape), 5)
        self.assertEqual(cut_distance((0, 0, 15, 10), (0, 0, 640, 640), self.shape), inf)
        self.assertEqual(internal_cut_edges((30, 0, 640, 300), self.shape), (True, False, False, True))
        self.assertAlmostEqual(border_taper(0, 8, floor=0.2), 0.2)
        self.assertAlmostEqual(border_taper(4, 8, floor=0.2), 0.6)
        self.assertEqual(border_taper(8, 8, floor=0.2), 1.0)
        self.assertEqual(border_taper(inf, 8, floor=0.2), 1.0)

    def test_ghost_is_replaced_and_boost_is_bounded(self):
        ghost = detection((20, 20, 32, 32), 0.02)
        strong = detection((21, 21, 33, 33), 0.75)
        self.assertEqual(fuse_preserving([ghost], [strong], iou_threshold=0.5, max_det=500), [ghost])
        for eta in (0, 0.25, 0.5, 1):
            with self.subTest(eta=eta):
                result = self.fuse([ghost], [strong], FusionConfig(eta=eta))
                self.assertEqual(len(result), 1)
                self.assertEqual(result[0]["xyxy"], strong["xyxy"])
                self.assertAlmostEqual(result[0]["confidence"], 0.75 + eta * 0.02 * 0.25)
        self.assertEqual(ghost["confidence"], 0.02)
        self.assertEqual(strong["confidence"], 0.75)
        self.assertEqual(upgrade_score(1, 0.9, 1), 1)

    def test_working_base_geometry_and_confidence_are_preserved(self):
        reliable = detection((20, 20, 32, 32), 0.25)
        ghost = detection((21, 21, 33, 33), 0.02)
        strong = detection((21, 21, 33, 33), 0.8)
        self.assertEqual(self.fuse([ghost, reliable], [strong], FusionConfig(eta=1)), [reliable, ghost])
        other_category = detection(strong["xyxy"], 0.8, category=1)
        self.assertEqual(self.fuse([reliable], [other_category]), [other_category, reliable])

    def test_disabled_refinement_is_bit_identical_to_legacy_result(self):
        base = [detection((20, 20, 32, 32), 0.5), detection((50, 50, 62, 62), 0.0625)]
        crop = [detection((21, 21, 33, 33), 0.875), detection((51, 51, 63, 63), 0.75),
                detection((80, 80, 92, 92), 0.5)]
        # Captured legacy output, including the stable tie order and exact boost.
        expected = [detection(crop[1]["xyxy"], 0.765625), base[0], crop[2]]
        config = FusionConfig(eta=1.0, refine_iou=None, refine_conf_margin=0.0625)
        actual = self.fuse(base, crop, config)
        self.assertEqual([pickle.dumps(row) for row in actual], [pickle.dumps(row) for row in expected])
        self.assertIs(actual[1], base[0])

    def test_refinement_respects_inclusive_iou_margin_and_class(self):
        base = dict(detection((20, 20, 40, 30), 0.5), marker="Scout")
        config = FusionConfig(refine_iou=0.65, refine_conf_margin=0.0625)
        for box, score, category, refined in (
            ((20, 20, 33, 30), 0.5625, 0, True),  # IoU exactly 0.65
            ((20, 20, 32.99, 30), 0.9, 0, False),
            ((20, 20, 34, 30), 0.56249, 0, False),
            ((20, 20, 34, 30), 0.9, 1, False),
        ):
            with self.subTest(box=box, score=score, category=category):
                crop = detection(box, score, category)
                result = self.fuse([base], [crop], config)
                scout = [row for row in result if row.get("marker") == "Scout"]
                self.assertEqual(scout, [dict(base, xyxy=list(box)) if refined else base])
                self.assertEqual(len(result), len(self.fuse([base], [crop], replace(config, refine_iou=None))))
        self.assertEqual(base["xyxy"], [20, 20, 40, 30])

    def test_refinement_ranks_calibrated_scores_and_breaks_ties_by_iou(self):
        base = [detection((20, 20, 40, 30), 0.25), detection((60, 20, 80, 30), 0.5)]
        crops = [detection((20, 20, 34, 30), 0.4), detection((20, 20, 39, 30), 0.39),
                 detection((20, 20, 37, 30), 0.4), detection((60, 20, 78, 30), 0.75)]
        config = FusionConfig(refine_iou=0.65, tau_by_budget={2: 0.4}, max_det=2)
        result = self.fuse(base, crops, config)
        self.assertEqual(result, [dict(base[1], xyxy=crops[3]["xyxy"]), dict(base[0], xyxy=crops[2]["xyxy"])])
        self.assertEqual([row["confidence"] for row in result], [0.5, 0.25])
        # A raw 0.40 falls below 0.25 after changing the calibration anchor.
        strict = replace(config, tau_by_budget={2: 0.45})
        self.assertEqual(self.fuse(base, crops[:3], strict), base[::-1])

    def test_refinement_config_validates_its_optional_fields(self):
        for value in (0, -0.5, 1.01, inf, float("nan")):
            with self.subTest(refine_iou=value), self.assertRaises(ValueError):
                FusionConfig(refine_iou=value)
        for value in (inf, -inf, float("nan")):
            with self.subTest(refine_conf_margin=value), self.assertRaises(ValueError):
                FusionConfig(refine_conf_margin=value)
        self.assertEqual(FusionConfig(refine_iou=1.0, refine_conf_margin=-0.05).refine_iou, 1.0)

    def test_base_ios_limits_fragments_by_class_area_and_reliability(self):
        reliable = detection((20, 20, 50, 50), 0.4)
        ghost = detection(reliable["xyxy"], 0.04)
        fragment = detection((20, 20, 33, 50), 0.8)
        misclassified = detection(fragment["xyxy"], 0.85, category=1)
        same = FusionConfig(ios_threshold=0.6)
        agnostic = replace(same, ios_class_agnostic=True)
        self.assertEqual(self.fuse([reliable], [fragment, misclassified], same), [misclassified, reliable])
        self.assertEqual(self.fuse([reliable], [fragment, misclassified], agnostic), [reliable])
        self.assertEqual(self.fuse([ghost], [fragment], same), [fragment, ghost])
        equal_area = detection(reliable["xyxy"], 0.7, category=1)
        self.assertEqual(self.fuse([reliable], [equal_area], agnostic), [equal_area, reliable])

    def test_cross_window_iou_and_ios_are_classwise(self):
        whole = detection((100, 100, 130, 130), 0.85)
        redundant = detection((101, 101, 131, 131), 0.8)
        fragment = detection((100, 100, 110, 130), 0.7)
        different_class = detection(fragment["xyxy"], 0.6, category=1)
        local = [[whole], [redundant, fragment, different_class]]
        windows = [self.window, (80, 0, 400, 320)]
        plain = fuse_ctcf([], local, windows, self.shape, budget=2)
        nested = fuse_ctcf([], local, windows, self.shape, budget=2,
                           config=FusionConfig(crop_ios_threshold=0.6))
        self.assertEqual(plain, [whole, fragment, different_class])
        self.assertEqual(nested, [whole, different_class])

    def test_scale_gating_is_640_referenced_and_can_be_edge_only(self):
        shape = (1280, 1280)
        regular_edge = detection((272, 10, 320, 58), 0.9)
        regular_inside = detection((100, 10, 148, 58), 0.8)
        small_edge = detection((298, 80, 320, 102), 0.7)
        local = [[regular_edge, regular_inside, small_edge]]
        hard = FusionConfig(regular_factor=0)
        edge_only = replace(hard, regular_edge_only=True, taper_px=8, taper_floor=0.25)
        self.assertEqual(fuse_ctcf([], local, [self.window], shape, budget=2, config=hard), [small_edge])
        result = fuse_ctcf([], local, [self.window], shape, budget=2, config=edge_only)
        self.assertEqual([r["xyxy"] for r in result], [regular_inside["xyxy"], small_edge["xyxy"]])
        self.assertAlmostEqual(result[1]["confidence"], 0.7 * 0.25)

    def test_budget_anchored_calibration_and_sorted_quota(self):
        np.testing.assert_allclose(calibrate_scores([0, 0.375, 1], 0.375, 0.75), [0, 0.25, 1])
        self.assertEqual(calibrate_scores([0.3], 0.3, 1.35)[0], 0.25)
        low = detection((20, 20, 30, 30), 0.05)
        crop = detection((50, 50, 60, 60), 0.25)
        config = FusionConfig(max_det=1, tau_by_budget={2: 0.25, 8: 0.4})
        self.assertEqual(self.fuse([low], [crop], config), [crop])
        result = fuse_ctcf([low], [[crop]], [self.window], self.shape, budget=8, config=config)
        self.assertEqual(result[0]["xyxy"], crop["xyxy"])
        self.assertLess(result[0]["confidence"], 0.25)

    def test_optional_matching_order_guard(self):
        reliable = detection((22, 20, 34, 32), 0.25)
        competitor = detection((15, 20, 27, 32), 0.7)
        distant = detection((100, 100, 112, 112), 0.8)
        config = FusionConfig(protect_match_order=True)
        result = self.fuse([reliable], [competitor, distant], config)
        self.assertEqual(result[:2], [distant, reliable])
        self.assertLess(result[2]["confidence"], 0.25)
        self.assertEqual(result[2]["xyxy"], competitor["xyxy"])

    def test_budget_prefix_empty_results_and_stable_ties(self):
        a = detection((20, 20, 30, 30), 0.3)
        b = detection((40, 40, 50, 50), 0.3)
        c = detection((60, 60, 70, 70), 0.9)
        local = [[b], [], [c]]
        windows = [self.window] * len(local)
        self.assertEqual(fuse_ctcf([a], local, windows, self.shape, budget=2), [a, b])
        self.assertEqual(fuse_ctcf([a], local, windows, self.shape, budget=0), [a])
        self.assertEqual(self.fuse([], [], FusionConfig(max_det=0)), [])
        with self.assertRaises(ValueError):
            fuse_ctcf([], local, windows[:1], self.shape, budget=2)
