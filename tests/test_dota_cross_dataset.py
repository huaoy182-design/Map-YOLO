"""CPU tests for DOTA labels, transfer metrics, and K8 packing."""

from pathlib import Path
import sys
from unittest import TestCase
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_dota_cross_dataset import (
    Box,
    Detection,
    DotaPipeline,
    RB8_K8,
    VISDRONE_VEHICLES,
    evaluate_vehicles,
    obb_to_hbb,
    remap_vehicles,
)


def detection(box: Box, confidence: float, class_id: int = 0) -> Detection:
    return dict(xyxy=list(box), confidence=confidence, class_id=class_id)


class DotaLabelsTest(TestCase):
    def test_rotated_vehicle_box_converts_to_native_xyxy(self):
        coords = "0.25 0.5 0.5 0.25 0.75 0.5 0.5 0.75"
        for category in (9, 10):
            with self.subTest(category=category):
                self.assertEqual(obb_to_hbb(f"{category} {coords}", 200, 80), (50, 20, 150, 60))
        for category in set(range(15)) - {9, 10}:
            with self.subTest(category=category):
                self.assertIsNone(obb_to_hbb(f"{category} {coords}", 200, 80))

    def test_clipping_and_degenerate_boxes(self):
        self.assertEqual(obb_to_hbb("9 -0.1 0.1 0.8 -0.2 1.3 0.8 0.1 1.4", 200, 80), (0, 0, 200, 80))
        self.assertIsNone(obb_to_hbb("10 -0.5 0.1 -0.1 0.2 -0.1 0.4 -0.5 0.3", 200, 80))
        self.assertIsNone(obb_to_hbb("10 0.5 0.1 0.5 0.2 0.5 0.4 0.5 0.3", 200, 80))
        self.assertIsNone(obb_to_hbb("", 200, 80))

    def test_remap_filters_predictions_without_mutating_the_sources(self):
        box = (1, 2, 3, 4)
        rows = [detection(box, cid / 10, cid) for cid in range(10)]
        self.assertEqual(VISDRONE_VEHICLES, {3, 4, 5, 8})
        self.assertEqual(remap_vehicles(rows), [detection(box, cid / 10) for cid in (3, 4, 5, 8)])
        self.assertEqual([row["class_id"] for row in rows], list(range(10)))


class DotaMetricsTest(TestCase):
    def test_ap_pools_scores_across_images_and_includes_low_score_detections(self):
        truth = [[(0, 0, 100, 100)], [(0, 0, 100, 100)]]
        predictions = [[detection((110, 0, 210, 100), 0.9)], [detection((0, 0, 82, 100), 0.2)]]
        metrics = evaluate_vehicles(predictions, truth)
        # One TP after one FP gives precision 1/2 through recall 1/2, at seven IoUs.
        ap50 = (51 / 101) * 0.5
        self.assertAlmostEqual(metrics["all_ap50"], ap50)
        self.assertAlmostEqual(metrics["all_ap50_95"], 0.7 * ap50)
        self.assertEqual(metrics["all_recall"], 0.0)
        self.assertEqual(metrics["all_precision"], 0.0)
        self.assertEqual(metrics["all_fp_per_image"], 0.5)

    def test_tiny_ignores_large_false_positives_and_matches_to_large_ground_truth(self):
        truth = [[(0, 0, 32, 32), (100, 0, 134, 32)]]
        predictions = [[
            detection((200, 0, 260, 60), 0.99),  # large unmatched
            detection((100, 0, 132, 32), 0.95),  # tiny, but matches large GT
            detection((300, 0, 320, 20), 0.9),    # tiny unmatched
            detection((0, 0, 34, 32), 0.8),      # large box that matches tiny GT
        ]]
        metrics = evaluate_vehicles(predictions, truth)
        self.assertEqual(metrics["all_recall"], 1.0)
        self.assertEqual(metrics["all_precision"], 0.5)
        self.assertEqual(metrics["all_fp_per_image"], 2)
        self.assertEqual(metrics["tiny_gt_count"], 1)
        self.assertEqual(metrics["tiny_recall"], 1.0)
        self.assertEqual(metrics["tiny_precision"], 0.5)
        self.assertEqual(metrics["tiny_fp_per_image"], 1)
        self.assertAlmostEqual(metrics["tiny_ap50"], 0.5)
        self.assertAlmostEqual(metrics["tiny_ap50_95"], 0.45)

    def test_greedy_matching_is_one_to_one_and_prefers_in_band_targets(self):
        tiny = (0, 0, 32, 32)
        regular = (0, 0, 34, 32)
        metrics = evaluate_vehicles([[detection(regular, 0.9), detection(tiny, 0.8), detection(tiny, 0.7)]],
                                    [[tiny, regular]])
        self.assertEqual(metrics["all_recall"], 1.0)
        self.assertEqual(metrics["all_fp_per_image"], 1)
        self.assertEqual(metrics["tiny_recall"], 1.0)
        self.assertEqual(metrics["tiny_fp_per_image"], 1)
        self.assertAlmostEqual(metrics["tiny_ap50_95"], 1.0)


class DotaK8PackingTest(TestCase):
    def test_k8_packs_two_960_canvases_and_unpacks_in_source_order(self):
        pipeline = object.__new__(DotaPipeline)
        pipeline.cfg = dict(window_cap=150, canvas_cap=600, gutter_px=32, gutter_tol_px=4.0)
        image = np.zeros((320, 8 * 320, 3), dtype=np.uint8)
        windows = [(x, 0, x + 320, 320) for x in range(0, image.shape[1], 320)]
        for index, (x1, _, x2, _) in enumerate(windows):
            image[:, x1:x2] = 50 + index
        seen: list[list[int]] = []

        def fake_forward(canvas, model, size, stage, profile, calls, *, cap):
            self.assertEqual(canvas.shape, (960, 960, 3))
            self.assertEqual((model, size, stage, cap), ("SniperNWD", 960, "sniper", 600))
            origins = [(0, 0), (496, 0), (0, 496), (496, 496)]
            seen.append([int(canvas[y + 232, x + 232, 0]) for x, y in origins])
            rows = np.array([[x, y, x + 464, y + 464, 0.8, 4] for x, y in origins], dtype=np.float64)
            return rows, None

        with patch.object(pipeline, "infer_frame_input", side_effect=fake_forward) as infer:
            local = pipeline._crop_predictions(image, RB8_K8, windows, None, None)
        self.assertEqual(infer.call_count, 2)
        self.assertEqual(seen, [[50, 51, 52, 53], [54, 55, 56, 57]])
        self.assertEqual([len(rows) for rows in local], [1] * 8)
        np.testing.assert_allclose([rows[0]["xyxy"] for rows in local], windows)
        self.assertEqual([rows[0]["class_id"] for rows in local], [4] * 8)
