"""CPU checks for the final Route B benchmark protocol and grid masks."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import run_route_b_final_benchmark as benchmark
from map_yolo.ctcf_fusion import FusionConfig
from map_yolo.semantic_prior import build_prior
from map_yolo.stage1_interface import draw_mask


class ReliableGridMaskTest(TestCase):
    def test_shrunk_union_matches_inter_area_without_image_allocation(self):
        shape, grid_shape = (1500, 2000), (36, 64)
        boxes = np.array([
            (-30.2, -10.1, 100.9, 100.6), (47.5, 58.2, 284.0, 315.9),
            (20.6, 62.5, 240.3, 159.9), (47.5, 58.2, 284.0, 315.9),
            (990.75, 700.1, 1140.5, 845.0), (1899.1, 1400.0, 2052.5, 1534.0),
            (791.75, 201.01, 800.75, 220.01), (2300.0, 600.0, 2500.0, 800.0),
        ])
        prior = np.ones(grid_shape, dtype=np.float32)
        mask = draw_mask(shape, boxes, kind="shrink", shrink=0.1)
        expected_occupancy = cv2.resize(mask.astype(np.float32), grid_shape[::-1], interpolation=cv2.INTER_AREA)
        original_result = build_prior(prior, reliable_mask=mask, mask_suppress=1.0)
        np.testing.assert_array_equal(original_result, 1 - expected_occupancy)

        real_zeros = np.zeros

        def small_zeros(dims, *args, **kwargs):
            self.assertLess(np.prod(dims), 10_000)
            return real_zeros(dims, *args, **kwargs)

        with patch("map_yolo.semantic_prior.cv2.resize", side_effect=AssertionError("resize called")), \
                patch("map_yolo.semantic_prior.np.zeros", side_effect=small_zeros) as zero_calls:
            fast = build_prior(prior, reliable_boxes=boxes, image_shape=shape, shrink=0.1, mask_suppress=1.0)
        self.assertTrue(zero_calls.called)
        error = np.abs((1 - fast) - expected_occupancy)
        self.assertLess(float(error.mean()), 0.02)
        np.testing.assert_allclose(fast, original_result, atol=4e-6)
        np.testing.assert_array_equal(prior, np.ones_like(prior))

    def test_box_occupancy_for_nonoverlap_and_overlap(self):
        prior = np.ones((2, 2), dtype=np.float32)
        # Two disjoint 10 x 20 strips occupy 40% of the same cell.
        disjoint = [(0, 0, 10, 20), (25, 0, 35, 20)]
        # The second pair overlaps by 10 x 20. Its union occupies 60%.
        overlapping = [(0, 0, 20, 20), (10, 0, 30, 20)]
        for boxes, remaining in ((disjoint, 0.75), (overlapping, 0.625)):
            with self.subTest(boxes=boxes):
                actual = build_prior(prior, reliable_boxes=boxes, image_shape=(80, 80),
                                     shrink=0, mask_suppress=1.0)
                np.testing.assert_allclose(actual, [[remaining, 1], [1, 1]], atol=1e-7)

    def test_empty_disabled_and_invalid_boxes(self):
        prior = np.ones((2, 3), dtype=np.float32)
        np.testing.assert_array_equal(build_prior(prior, reliable_boxes=[], image_shape=(100, 100)), prior)
        np.testing.assert_array_equal(build_prior(prior, reliable_boxes=[float("nan")], mask_suppress=0), prior)
        with self.assertRaisesRegex(ValueError, "image_shape"):
            build_prior(prior, reliable_boxes=[(0, 0, 50, 50)])
        with self.assertRaisesRegex(ValueError, "single suppression source"):
            build_prior(prior, reliable_mask=prior, reliable_boxes=[], image_shape=(100, 100))
        with self.assertRaisesRegex(ValueError, r"\(M, 4\)"):
            build_prior(prior, reliable_boxes=[(0, 0, 1)], image_shape=(100, 100))


def _split(first_scene):
    images = [dict(id=image_id, file_name=f"{first_scene + image_id // 5:07d}_{image_id:06d}.jpg",
                   scene_id=f"{first_scene + image_id // 5:07d}", width=1920, height=1080)
              for image_id in range(1, 51)]
    split = dict(image_root="images", categories=[dict(id=1, name="pedestrian")], images=images)
    for index, key in enumerate(benchmark.ANNOTATION_KEYS):
        split[key] = [dict(id=index * 50 + row["id"], image_id=row["id"], category_id=1,
                           bbox=[1, 1, 10, 12], raw_bbox=[1, 1, 10, 12], source_line=index + 1)
                      for row in images]
    return split


class CleanSelectionTest(TestCase):
    def test_merge_reindexes_collisions_without_losing_annotations(self):
        development, parameters = _split(1), _split(100)
        originals = deepcopy((development, parameters))
        clean = benchmark.merge_clean_100(development, parameters)
        self.assertEqual((development, parameters), originals)
        self.assertEqual([row["id"] for row in clean["images"]], list(range(1, 101)))
        original_images = development["images"] + parameters["images"]
        self.assertEqual([row["file_name"] for row in clean["images"]],
                         [row["file_name"] for row in original_images])
        annotation_ids = []
        for key in benchmark.ANNOTATION_KEYS:
            rows = clean[key]
            self.assertEqual(len(rows), 100)
            self.assertEqual([row["image_id"] for row in rows], list(range(1, 101)))
            annotation_ids.extend(row["id"] for row in rows)
            self.assertEqual([{k: v for k, v in row.items() if k not in {"id", "image_id"}} for row in rows],
                             [{k: v for k, v in row.items() if k not in {"id", "image_id"}}
                              for row in development[key] + parameters[key]])
        self.assertEqual(sorted(annotation_ids), list(range(1, 401)))

    def test_merge_rejects_an_orphan_or_duplicate_frame(self):
        development, parameters = _split(1), _split(100)
        parameters["annotations"][0]["image_id"] = 999
        with self.assertRaisesRegex(ValueError, "unknown source image ID"):
            benchmark.merge_clean_100(development, parameters)
        with self.assertRaisesRegex(ValueError, "duplicate VisDrone image"):
            benchmark.merge_clean_100(development, _split(1))

    def test_scene_audit_checks_all_pairs(self):
        keys = ("train_union", "clean_100", "official_val")
        disjoint = dict(zip(keys, ({"0000001"}, {"0000002"}, {"0000003"})))
        benchmark.assert_scene_disjoint(**disjoint)
        for i, left in enumerate(keys):
            for right in keys[i + 1:]:
                with self.subTest(left=left, right=right):
                    overlap = dict(disjoint, **{right: disjoint[right] | disjoint[left]})
                    with self.assertRaisesRegex(ValueError, f"{left}/{right}: "):
                        benchmark.assert_scene_disjoint(**overlap)

    def test_official_annotations_are_gated_by_a_freeze(self):
        with TemporaryDirectory() as folder:
            with patch.object(benchmark, "FROZEN", Path(folder) / "missing.json"), \
                    patch.object(benchmark, "_load_gt") as load:
                with self.assertRaisesRegex(FileNotFoundError, "stage selection"):
                    benchmark.official_val()
                load.assert_not_called()

    def test_calibration_selects_highest_tiny_ap_within_both_constraints(self):
        def fake_score(groups, scout_hits, regular_floor):
            method, config = groups
            tau = config.tau_by_budget[4]
            tiny = tau + (0.01 if method.sniper == "SniperNWD" else 0.0)
            lost = int(tau == 0.36)
            regular = 0.69 if tau == 0.30 else 0.70
            self.assertEqual(scout_hits, {method.scout})
            return dict(tiny_ap50_95=tiny, regular_ap50_95=regular, lost=lost,
                        eligible=lost == 0 and regular >= regular_floor)

        scorer = SimpleNamespace(fusion=FusionConfig(), calibration_score=fake_score)
        with patch.object(benchmark, "_grouped_fusion", side_effect=lambda _, __, method, config: (method, config)), \
                patch("builtins.print"):
            rows, selected = benchmark._calibrate([], scorer, {"T0_640": {"T0_640"}, "T10": {"T10"}}, 0.6985)
        self.assertEqual(len(rows), 48 * len(benchmark.ROUTES))
        self.assertEqual(set(selected), {"T0_640", "SniperNWD"})
        for winner in selected.values():
            self.assertEqual(winner["tau_4"], 0.25)
            self.assertEqual(winner["fusion"]["tau_by_budget"], {4: 0.25})
            self.assertTrue(winner["eligible"])


class CachedInferenceTest(TestCase):
    def test_frame_reuses_scouts_windows_and_identical_canvases(self):
        pipeline = object.__new__(benchmark.FinalPipeline)
        pipeline.cfg = dict(predict={"max_det": 1000}, base_cap=300, crop_side=320, budget=4,
                            sahi_overlap=0.2, residual={"method": "average", "size": 640},
                            blur_kernel=7, top_k=3)
        pipeline.fusion = FusionConfig()
        windows = [(i * 4, 0, i * 4 + 320, 320) for i in range(4)]
        pipeline.infer_frame_input = lambda *args, **kwargs: (np.empty((0, 6)), np.ones((1, 1)))
        with patch.object(pipeline, "infer_frame_input", wraps=pipeline.infer_frame_input) as forward, \
                patch.object(pipeline, "_reliable", return_value=([], [])) as reliable, \
                patch.object(pipeline, "_select", return_value=windows) as select, \
                patch.object(pipeline, "_crop_predictions", return_value=[[] for _ in windows]) as crop, \
                patch("run_route_b_final_benchmark.make_response", return_value=(np.ones((1, 1)), {})) as residual, \
                patch("map_yolo.benchmark_windows.sahi_windows", return_value=(windows, 4)) as grid:
            frame = pipeline.frame(np.zeros((400, 400, 3), np.uint8), benchmark.METHODS)
        self.assertEqual([(call.args[1], call.args[2]) for call in forward.call_args_list],
                         [("T0_640", 512), ("T0_640", 640), ("T0_640", 1280), ("T10", 512)])
        self.assertEqual([call.kwargs["semantic"] for call in forward.call_args_list], [True, False, False, True])
        self.assertEqual(reliable.call_count, 2)
        self.assertEqual(select.call_count, 4)
        self.assertEqual(crop.call_count, 6)
        residual.assert_called_once()
        grid.assert_called_once()
        self.assertIs(frame.local[benchmark.ROUTES[2].name], frame.local[benchmark.GRID.name])
        self.assertEqual(set(frame.scouts), {"T0_640", "T10"})


class TimingScheduleTest(TestCase):
    def test_every_image_method_pair_runs_once_in_each_direction(self):
        images = tuple(f"image_{index:02d}" for index in range(30))
        methods = tuple(method.name for method in benchmark.TIMED_METHODS)
        observations, positions = Counter(), {}
        schedule = list(benchmark.interleaved_schedule(images, methods))
        self.assertEqual([(repeat, index, image) for repeat, index, image, _ in schedule],
                         [(repeat, index, image) for repeat in range(2) for index, image in enumerate(images)])
        for repeat, index, image, order in schedule:
            reverse = bool((repeat + index) % 2)
            self.assertEqual(order, methods[::-1] if reverse else methods)
            for position, method in enumerate(order):
                observations[image, method, reverse] += 1
                positions[repeat, image, method] = position
        self.assertEqual(observations, Counter({(image, method, reverse): 1 for image in images
                                                for method in methods for reverse in (False, True)}))
        for image in images:
            for method in methods:
                self.assertEqual(positions[0, image, method] + positions[1, image, method], len(methods) - 1)
