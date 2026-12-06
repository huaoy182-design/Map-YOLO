"""CPU regressions for dense SCAHI extraction, fusion and exact iso-FP evaluation."""

from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from math import inf, pi, sin
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_controlled_fusion_and_testdev as benchmark
from run_route_b_final_benchmark import FinalQuality, FrameCache
from study_route_b_priors_and_packing import RANGES
from map_yolo.canvas_packing import pack_windows_canvas, unpack_canvas_detections
from map_yolo.ctcf_fusion import FusionConfig
from map_yolo.scale_metrics import _evaluate, _point_stats
from map_yolo.scahi_fusion import (
    EPS, PRESET_VISDRONE_F5, PRESET_YOLO26_REFINED_F13, _border,
    dense_from_packed_canvas, dense_from_tile, dense_from_whole, fuse_scahi,
)
from map_yolo.stage1 import Prepared


class ScahiFusionTest(TestCase):
    def test_border_weights_partition_unity_over_overlapping_tiles(self):
        tiles = torch.tensor([[0, 0, 60, 80], [40, 0, 100, 80]], dtype=torch.float64)
        xs = torch.tensor([0, 20, 40, 45, 50, 60, 100, 101], dtype=torch.float64)
        weights, count = _border(xs, torch.full_like(xs, 40), tiles, 100, 80, 0.2)
        ramp = sin(pi / 2 * 5 / 12) ** 2
        np.testing.assert_allclose(weights.numpy(), [
            [1, 0], [1, 0], [1, 0], [1 / (1 + ramp), ramp / (1 + ramp)],
            [0.5, 0.5], [0, 1], [0, 1], [0, 0],
        ], atol=1e-12)
        self.assertEqual(count.tolist(), [1, 1, 2, 2, 2, 2, 1, 0])

    def test_level_coverage_suppresses_score_even_when_tiles_have_no_detections(self):
        box = [43, 33, 57, 47]
        windows = [(0, 0, 60, 80), (40, 0, 100, 80)]
        params = PRESET_YOLO26_REFINED_F13
        whole = fuse_scahi([box], [[0.8]], [], [], [], [], (80, 100), params, nc=1)
        blank = fuse_scahi([box], [[0.8]], [], [], [], windows, (80, 100), params, nc=1)
        partial = fuse_scahi([box], [[0.8]], [box], [[0.8]], [0], windows, (80, 100), params, nc=1)
        both = fuse_scahi([box], [[0.8]], [box, box, box], [[0.8], [0.7], [0.8]], [0, 0, 1],
                          windows, (80, 100), params, nc=1)
        for actual, expected in (
            (whole, 0.8 / (1 + EPS)), (blank, 0.8 / (2 + EPS)),
            (partial, (0.8 + 0.5 * 0.8) / (2 + EPS)), (both, 1.6 / (2 + EPS)),
        ):
            self.assertEqual(len(actual), 1)
            self.assertAlmostEqual(actual[0]["confidence"], expected, places=12)
            np.testing.assert_allclose(actual[0]["xyxy"], box, atol=1e-12)

    def test_finer_cells_separate_crowded_tiny_objects(self):
        boxes = [[31.5, 31.5, 49.5, 49.5], [34.5, 31.5, 52.5, 49.5]]
        common = (boxes, [[0.8], [0.8]], [], [], [], [], (1280, 1280))
        coarse = fuse_scahi(*common, PRESET_VISDRONE_F5, nc=1)
        fine = fuse_scahi(*common, PRESET_YOLO26_REFINED_F13, nc=1)
        self.assertEqual(len(coarse), 1)
        np.testing.assert_allclose(coarse[0]["xyxy"], [33, 31.5, 51, 49.5])
        self.assertEqual(len(fine), 2)
        np.testing.assert_allclose(sorted(row["xyxy"] for row in fine), boxes)

    def test_empty_filtered_and_degenerate_inputs(self):
        params = PRESET_VISDRONE_F5
        for boxes, probs in (([], []), ([[1, 2, 1, 3]], [[0.99]]), ([[1, 2, 9, 10]], [[0.001]])):
            with self.subTest(boxes=boxes):
                self.assertEqual(fuse_scahi(boxes, probs, [], [], [], [], (80, 100), params, nc=1), [])

    def test_class_order_score_ties_and_cap(self):
        box = [40, 40, 60, 60]
        params = replace(PRESET_VISDRONE_F5, top_k=2)
        rows = fuse_scahi([box], [[0.7, 0.7, 0.8]], [], [], [], [], (100, 100), params, nc=3)
        self.assertEqual([row["class_id"] for row in rows], [2, 0])


class DenseExtractionTest(TestCase):
    def test_canvas_round_trip_matches_existing_unpacker(self):
        image = np.zeros((100, 160, 3), dtype=np.uint8)
        windows = [(5, 10, 37, 74), (50, 12, 130, 52)]
        canvas, layout = pack_windows_canvas(image, windows, tile_px=64, gutter_px=32)
        prepared = Prepared(torch.empty(0), canvas.shape[:2], (160, 320))
        # Letterbox with 2x gain and a 16px top pad. Include a gray-centered
        # box, excess neighbor penetration, allowed 4px penetration and low score.
        boxes = [
            (10, 12, 30, 40), (106, 8, 138, 40), (68, 8, 92, 32),
            (0, 5, 104, 35), (0, 10, 100, 34), (20, 10, 35, 32),
        ]
        scores = [0.55, 0.6, 0.65, 0.7, 0.75, 0.001]
        raw = torch.tensor([
            [x1 + x2, y1 + y2 + 16, 2 * (x2 - x1), 2 * (y2 - y1), score, score / 4]
            for (x1, y1, x2, y2), score in zip(boxes, scores)
        ], dtype=torch.float16).T.unsqueeze(0)
        decoded, probs, ids = dense_from_packed_canvas(raw, prepared, layout, nc=2)
        self.assertEqual(ids.tolist(), [0, 0, 1])
        self.assertEqual((decoded.dtype, probs.dtype, ids.dtype), (torch.float32, torch.float32, torch.int64))
        self.assertEqual(probs.tolist(), raw[0, 4:][:, [0, 4, 1]].T.float().tolist())
        standard = unpack_canvas_detections(np.asarray([(*box, score, 0) for box, score in zip(boxes, scores)][:-1]),
                                            layout)
        np.testing.assert_allclose(decoded.numpy(), [row["xyxy"] for rows in standard for row in rows])
        slot_object = SimpleNamespace(slots=layout)
        np.testing.assert_array_equal(dense_from_packed_canvas(raw, prepared, slot_object, nc=2)[2], ids)

    def test_sequential_remap_and_low_score_prefilter(self):
        raw = torch.tensor([[[20, 8], [20, 8], [8, 4], [8, 4], [0.8, 0.001]]])
        prepared = Prepared(torch.empty(0), (32, 32), (64, 64))
        boxes, probs = dense_from_whole(raw, prepared, nc=1)
        tile_boxes, tile_probs, ids = dense_from_tile(raw, prepared, (100, 32, 132, 64), 3, nc=1)
        self.assertEqual(boxes.tolist(), [[8.0, 8.0, 12.0, 12.0]])
        self.assertEqual(tile_boxes.tolist(), [[108.0, 40.0, 112.0, 44.0]])
        self.assertEqual(probs.tolist(), tile_probs.tolist())
        self.assertEqual(ids.tolist(), [3])


def _prediction(box: list[int], score: float) -> dict:
    return dict(xyxy=box, confidence=score, class_id=0)


def _annotation(identity: int, image: int, bbox: list[int], category: int = 1) -> dict:
    return dict(id=identity, image_id=image, category_id=category, bbox=bbox, raw_bbox=bbox,
                area=bbox[2] * bbox[3], iscrowd=0)


class IsoFPTest(TestCase):
    def test_prefix_sweep_equals_brute_force_re_evaluation(self):
        gt = dict(
            images=[dict(id=i, width=640, height=640) for i in (1, 2)],
            categories=[dict(id=i, name=str(i)) for i in range(1, 11)],
            annotations=[
                _annotation(1, 1, [10, 10, 8, 8]), _annotation(2, 1, [13, 10, 8, 8]),
                _annotation(3, 1, [200, 200, 30, 30]), _annotation(4, 2, [10, 10, 8, 8]),
            ],
            ignored_annotations=[_annotation(5, 1, [50, 50, 14, 14])],
            ignored_regions=[_annotation(6, 1, [80, 80, 40, 40], category=0)],
            other_annotations=[],
        )
        predictions = {
            1: [_prediction([51, 51, 58, 58], 0.99), _prediction([90, 90, 98, 98], 0.98),
                _prediction([78, 40, 98, 60], 0.95), _prediction([52, 52, 59, 59], 0.94),
                _prediction([10, 10, 18, 18], 0.91), _prediction([10, 10, 18, 18], 0.90),
                _prediction([13, 10, 21, 18], 0.80), _prediction([200, 200, 230, 230], 0.25)],
            2: [_prediction([10, 10, 18, 18], 0.90), _prediction([35, 35, 42, 42], 0.75),
                _prediction([35, 35, 41, 41], 0.25)],
        }
        evaluator = FinalQuality(gt, {}, FusionConfig())
        grouped = {}
        for identity, rows in predictions.items():
            excluded = evaluator.excluded_boxes(identity, FrameCache((640, 640), {identity: rows}, {}, {}, {}))
            grouped.update(evaluator.grouped(identity, rows, excluded))
        self.assertNotIn(0.98, [score for score, _ in grouped[1, 1]])

        def evaluate(tau: float):
            filtered = {key: [r for r in rows if r[0] >= tau] for key, rows in grouped.items()}
            with redirect_stdout(StringIO()):
                return _evaluate(evaluator.truth, filtered, evaluator.scales, RANGES[:2], [0.5], 500, ap=False)

        full = evaluate(-inf)
        reference = evaluate(0.25)
        ref_tiny = _point_stats(reference, RANGES[1])["false_positives"] / 2
        ref_all = _point_stats(reference, RANGES[0])["false_positives"] / 2
        budgets = (0.0, 0.5, 1.0, 1.5, 5.0)
        sweep = benchmark.iso_fp_tiny_recall(full, ref_tiny_fp=ref_tiny, ref_all_fp=ref_all,
                                            tiny_budgets=budgets, all_budgets=budgets)
        self.assertEqual(sweep["tiny_recall_at_tiny_fp_0.0"], 1 / 3)
        self.assertEqual(sweep["tiny_recall_at_all_fp_0.0"], 0)
        self.assertEqual(sweep["tiny_recall_at_tiny_fp_0.5"], 1)
        self.assertEqual(_point_stats(full, RANGES[0])["ignored_predictions"], 2)

        snapshots = {}
        for tau in {inf, *(score for rows in grouped.values() for score, _ in rows)}:
            point = evaluate(tau)
            for past, present in zip(full.evalImgs, point.evalImgs, strict=True):
                if past is None or present is None:
                    continue
                take = np.asarray(past["dtScores"]) >= tau
                np.testing.assert_array_equal(present["dtScores"], np.asarray(past["dtScores"])[take])
                np.testing.assert_array_equal(present["dtIgnore"], past["dtIgnore"][:, take])
                np.testing.assert_array_equal(present["dtMatches"], past["dtMatches"][:, take])
            snapshots[tau] = [_point_stats(point, area) for area in RANGES[:2]]
        for kind, area, ref in (("all", 0, ref_all), ("tiny", 1, ref_tiny)):
            for label, budget in [*((str(b), b) for b in budgets), ("ref", ref)]:
                tau = min(tau for tau, stats in snapshots.items() if stats[area]["false_positives"] / 2 <= budget)
                overall, tiny = snapshots[tau]
                expected_fp = (overall if area == 0 else tiny)["false_positives"] / 2
                self.assertEqual(sweep[f"tiny_recall_at_{kind}_fp_{label}"], tiny["recall"])
                self.assertEqual(sweep[f"achieved_fp_per_image_at_{kind}_fp_{label}"], expected_fp)
                selected_tau = sweep[f"threshold_at_{kind}_fp_{label}"]
                selected = _point_stats(evaluate(selected_tau if selected_tau is not None else inf), RANGES[1])
                for key in ("true_positives", "false_positives", "ground_truth_count"):
                    self.assertEqual(selected[key], tiny[key])


class ControlledLineupTest(TestCase):
    def test_groups_reuse_scout_selection_and_share_views_of_local_forwards(self):
        pipeline = benchmark.ControlledPipeline.__new__(benchmark.ControlledPipeline)
        pipeline.cfg = dict(predict=dict(max_det=1000), base_cap=300, budget=4)
        pipeline.device = torch.device("cpu")
        pipeline.fusion = FusionConfig()
        dense = (torch.empty((0, 4)), torch.empty((0, 10)))
        dense_tiles = (*dense, torch.empty(0, dtype=torch.long))
        scout = benchmark.Forward(np.empty((0, 6), dtype=np.float32), p_obj=object(), dense=dense)
        pipeline.forward = Mock(return_value=scout)
        pipeline._p3_windows = Mock(return_value=((0, 0, 320, 320),))
        pipeline._locals = Mock(side_effect=lambda *a, **k: ([[] for _ in a[2]], dense_tiles))
        groups = benchmark.VAL_GROUPS
        configs = {group.route.name: FusionConfig(tau_by_budget={4: 0.20}) for group in groups}
        with patch.object(benchmark, "fuse_scahi", return_value=[]) as scahi:
            outputs, _ = pipeline.predict_frame(np.zeros((640, 640, 3), dtype=np.uint8),
                                                (benchmark.BASELINES[0],), groups, configs)
        self.assertEqual(len(outputs), 21)
        pipeline.forward.assert_called_once()
        self.assertTrue(pipeline.forward.call_args.kwargs["decoded"])
        self.assertTrue(pipeline.forward.call_args.kwargs["dense"])
        pipeline._p3_windows.assert_called_once()
        self.assertEqual(pipeline._locals.call_count, 4)
        self.assertTrue(all(call.kwargs["decoded"] and call.kwargs["dense"]
                            for call in pipeline._locals.call_args_list))
        self.assertEqual(Counter(call.args[7].cell_factor for call in scahi.call_args_list), {5.0: 4, 13.0: 4})
        self.assertTrue(all(call.args[0] is dense[0] and call.args[2] is dense_tiles[0]
                            for call in scahi.call_args_list))
