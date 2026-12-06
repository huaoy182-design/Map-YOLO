"""CPU unit tests for full-grid slicing, external fusion and seed aggregation."""

from collections import Counter
from math import sqrt
from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_external_baselines as external
from benchmark_external_baselines import Detection, full_sahi_grid, fuse_sahi_nms, fuse_sahi_wbf
from eval_route_b_3seed import SEED_METRICS, aggregate_multiseed
from map_yolo.ctcf_fusion import FusionConfig


def detection(box: tuple[float, float, float, float], score: float, category: int = 0) -> Detection:
    return dict(xyxy=list(box), confidence=score, class_id=category)


class FullGridTest(TestCase):
    def test_edge_tiles_shift_inward_and_keep_the_native_side(self):
        self.assertEqual(full_sahi_grid((13, 19, 3), 8, overlap=0.25), [
            (0, 0, 8, 8), (6, 0, 14, 8), (11, 0, 19, 8),
            (0, 5, 8, 13), (6, 5, 14, 13), (11, 5, 19, 13),
        ])

    def test_rounded_stride_on_each_axis(self):
        # 8 * (1 - 0.2) rounds to 6, independently of the boundary adjustment.
        self.assertEqual([window[0] for window in full_sahi_grid((8, 26), 8)], [0, 6, 12, 18])
        # 7 * (1 - 0.2) rounds up to 6.
        self.assertEqual([window[1] for window in full_sahi_grid((26, 7), 7)], [0, 6, 12, 18, 19])
        self.assertEqual([window[0] for window in full_sahi_grid((320, 1024), 320)], [0, 256, 512, 704])

    def test_complete_pixel_coverage_including_small_and_exact_fit_images(self):
        for height, width, side, overlap in [
            (3, 5, 8, 0.2), (5, 31, 8, 0.2), (32, 8, 8, 0),
            (8, 8, 8, 0.2), (41, 37, 13, 0.35), (1080, 1920, 640, 0.2),
        ]:
            with self.subTest(shape=(height, width), side=side, overlap=overlap):
                tiles = full_sahi_grid((height, width), side, overlap)
                self.assertEqual(len(tiles), len(set(tiles)))
                covered = np.zeros((height, width), dtype=bool)
                for x1, y1, x2, y2 in tiles:
                    self.assertTrue(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height)
                    self.assertEqual((y2 - y1, x2 - x1), (min(side, height), min(side, width)))
                    covered[y1:y2, x1:x2] = True
                self.assertTrue(covered.all())

    def test_rejects_invalid_overlap_and_zero_stride(self):
        for overlap in (-0.1, 1.0, 0.99):
            with self.subTest(overlap=overlap), self.assertRaises(ValueError):
                full_sahi_grid((12, 12), 8, overlap)


class NmsTest(TestCase):
    def test_greedy_suppression_is_class_wise_and_globally_ranked(self):
        base = detection((0, 0, 10, 10), 0.7)
        same_class = detection((1, 0, 11, 10), 0.9)
        other_class = detection((0, 0, 10, 10), 0.8, 1)
        distant = detection((0, 20, 10, 30), 0.6)
        self.assertEqual(fuse_sahi_nms([base], [[distant], [other_class, same_class]]),
                         [same_class, other_class, distant])

    def test_suppressed_boxes_cannot_suppress_later_boxes(self):
        first = detection((0, 0, 10, 10), 0.9)
        bridge = detection((3, 0, 13, 10), 0.8)
        last = detection((6, 0, 16, 10), 0.7)
        self.assertEqual(fuse_sahi_nms([first], [[bridge], [last]]), [first, last])

    def test_cap_and_empty_inputs(self):
        low = detection((0, 0, 10, 10), 0.6)
        high = detection((0, 0, 10, 10), 0.9, 1)
        self.assertEqual(fuse_sahi_nms([low], [[high]], max_det=1), [high])
        self.assertEqual(fuse_sahi_nms([high], [], max_det=0), [])
        self.assertEqual(fuse_sahi_nms([], [[], []]), [])


class WbfTest(TestCase):
    def test_weighted_coordinates_and_score(self):
        base = detection((0, 0, 10, 10), 0.8)
        tile = detection((2, 0, 12, 10), 0.4)
        fused, = fuse_sahi_wbf([base], [[tile]], windows=[(0, 0, 20, 20)])
        np.testing.assert_allclose(fused["xyxy"], [2 / 3, 0, 10 + 2 / 3, 10])
        self.assertAlmostEqual(fused["confidence"], 0.6)
        self.assertEqual(base["xyxy"], [0, 0, 10, 10])
        self.assertEqual(tile["xyxy"], [2, 0, 12, 10])

    def test_sparse_tiles_use_only_covering_sources(self):
        windows = [(x, 0, x + 32, 32) for x in range(0, 320, 32)]
        original = detection((2, 3, 12, 13), 0.8)
        single, = fuse_sahi_wbf([], [[original], *([[]] * 9)], windows=windows)
        pair, = fuse_sahi_wbf([original], [[original], *([[]] * 9)], windows=windows)
        self.assertAlmostEqual(single["confidence"], 0.4)
        self.assertAlmostEqual(pair["confidence"], 0.8)

    def test_empty_overlapping_tile_contributes_at_final_fused_center(self):
        base = detection((8, 0, 12, 4), 0.9)
        tile = detection((7, 0, 11, 4), 0.6)
        fused, = fuse_sahi_wbf([base], [[tile], []], windows=[(0, 0, 10, 10), (9, 0, 20, 10)])
        self.assertAlmostEqual(fused["xyxy"][0], 7.6)
        self.assertAlmostEqual(fused["confidence"], 0.75 * 2 / 3)

    def test_half_open_coverage_at_window_edge(self):
        base = detection((8, 0, 12, 4), 0.8)
        fused, = fuse_sahi_wbf([base], [[], []], windows=[(0, 0, 10, 10), (10, 0, 20, 10)])
        self.assertAlmostEqual(fused["confidence"], 0.4)

    def test_class_separation_cluster_cap_and_score_filter(self):
        one = detection((0, 0, 10, 10), 0.9)
        two = detection((0, 0, 10, 10), 0.7)
        three = detection((0, 0, 10, 10), 0.5)
        other_class = detection((0, 0, 10, 10), 0.8, 1)
        below_threshold = detection((20, 0, 30, 10), 0.0005)
        threshold = detection((40, 0, 50, 10), 0.001, 2)
        args = ([one, two, other_class], [[three, below_threshold, threshold]])
        results = fuse_sahi_wbf(*args)
        self.assertEqual([row["class_id"] for row in results], [0, 1, 2])
        np.testing.assert_allclose([row["confidence"] for row in results], [0.7, 0.4, 0.0005])
        self.assertEqual(fuse_sahi_wbf(*args, max_det=1), results[:1])

    def test_matches_at_the_iou_threshold(self):
        first = detection((0, 0, 3, 3), 0.8)
        second = detection((1, 0, 4, 3), 0.8)
        self.assertEqual(len(fuse_sahi_wbf([first], [[second]], iou_thr=0.5)), 1)

    def test_empty_and_misaligned_input(self):
        self.assertEqual(fuse_sahi_wbf([], []), [])
        self.assertEqual(fuse_sahi_wbf([], [[]], windows=[(0, 0, 10, 10)]), [])
        with self.assertRaises(ValueError):
            fuse_sahi_wbf([], [[]], windows=[])


class MultiseedTest(TestCase):
    @staticmethod
    def rows():
        return [dict(method=method, seed=seed,
                     **{metric: value + offset + index for index, metric in enumerate(SEED_METRICS)})
                for seed, value in [(2026, 3), (42, 1), (1337, 2)]
                for method, offset in [("RB6", 0), ("RB7", 10)]]

    def test_mean_and_both_standard_deviations_are_per_route_and_metric(self):
        summary = {row["method"]: row for row in aggregate_multiseed(self.rows())}
        self.assertEqual(set(summary), {"RB6", "RB7"})
        for method, offset in [("RB6", 0), ("RB7", 10)]:
            row = summary[method]
            self.assertEqual((row["n_seeds"], row["std_ddof"], row["std_population_ddof"]), (3, 1, 0))
            for index, metric in enumerate(SEED_METRICS):
                self.assertEqual(row[f"{metric}_mean"], 2 + offset + index)
                self.assertAlmostEqual(row[f"{metric}_std"], 1)
                self.assertAlmostEqual(row[f"{metric}_std_population"], sqrt(2 / 3))

    def test_missing_or_duplicate_seed_is_rejected(self):
        rows = self.rows()
        with self.assertRaisesRegex(ValueError, "exactly one result per seed"):
            aggregate_multiseed(rows[:-1])
        with self.assertRaisesRegex(ValueError, "Duplicate result"):
            aggregate_multiseed([*rows, rows[0]])


class EvaluationCacheTest(TestCase):
    def test_one_scout_and_one_inference_per_native_tile_for_all_fusions(self):
        settings = dict(predict=dict(conf=0.001, max_det=1000), base_cap=300)
        config = FusionConfig(tau_by_budget={4: 0.2})
        pixels = np.zeros((330, 650, 3), dtype=np.uint8)
        with (
            patch.object(external, "load_official_gt", return_value={"images": [{"id": 1}]}),
            patch.object(external, "official_images", return_value=iter([(1, pixels)])),
            patch.object(external, "FinalPipeline") as pipeline_type,
            patch.object(external, "FinalQuality") as quality_type,
            patch.object(external, "sha256", return_value="test-digest"),
            patch.object(external, "_environment", return_value={}),
        ):
            pipeline = pipeline_type.return_value
            pipeline.cfg = settings
            pipeline.fusion = config
            pipeline.infer_frame_input.return_value = (np.empty((0, 6)), None)
            quality = quality_type.return_value
            quality.grouped.return_value = {}
            quality.summary.return_value = dict(
                bands={band: dict.fromkeys(metrics, 0.0) for band, metrics in external.METRICS.items()},
            )
            report = external._evaluate(settings, {}, config)

        calls = pipeline.infer_frame_input.call_args_list
        self.assertEqual(Counter(call.args[2] for call in calls), {512: 1, 320: 6, 640: 2})
        self.assertEqual([row["mean_windows"] for row in report["rows"]], [6, 6, 6, 2, 2])
