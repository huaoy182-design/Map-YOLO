"""同尺寸对照的窗口坐标、稳定排序与预算前缀测试。"""

import json
import unittest
from pathlib import Path

import numpy as np
from sahi.slicing import get_slice_bboxes

from map_yolo.benchmark_windows import random_windows, sahi_windows, windows_for
from map_yolo.stage2 import residual_detect


class SahiControlTests(unittest.TestCase):
    def test_farthest_prefix_is_a_stable_subset_of_native_grid(self):
        shape = (640, 640, 3)
        native, count = sahi_windows(shape, side=320, overlap=0)
        expected = [tuple(box) for box in get_slice_bboxes(640, 640, 320, 320,
                                                          overlap_height_ratio=0, overlap_width_ratio=0)]
        self.assertEqual(native, expected)
        self.assertEqual(count, 4)
        prefix, _ = sahi_windows(shape, side=320, overlap=0, budget=2)
        ordered, _ = sahi_windows(shape, side=320, overlap=0, budget=99)
        self.assertCountEqual(ordered, native)
        self.assertEqual(prefix, [(0, 0, 320, 320), (320, 320, 640, 640)])
        self.assertEqual(ordered[:2], prefix)

    def test_overlap_and_narrow_original_remain_native(self):
        native, count = sahi_windows((125, 915, 3), side=320, overlap=0.2)
        self.assertEqual(count, len(native))
        self.assertEqual(native[0], (0, 0, 320, 125))
        self.assertEqual(native[-1], (595, 0, 915, 125))
        limited, count = sahi_windows((23, 17, 3), side=320, overlap=0.2, budget=8)
        self.assertEqual((limited, count), ([(0, 0, 17, 23)], 1))


class RandomControlTests(unittest.TestCase):
    def test_seeded_prefixes_and_image_names(self):
        shape = (1024, 768, 3)
        draws = random_windows(shape, side=320, budget=32, seed=42, image_name="a.jpg")
        prefix = random_windows(shape, side=320, budget=8, seed=42, image_name="a.jpg")
        self.assertEqual(draws[:8], prefix)
        self.assertEqual(len(set(draws)), 32)
        self.assertNotEqual(draws, random_windows(shape, side=320, budget=32, seed=7, image_name="a.jpg"))
        self.assertNotEqual(draws, random_windows(shape, side=320, budget=32, seed=42, image_name="b.jpg"))
        for x1, y1, x2, y2 in draws:
            self.assertEqual((x2 - x1, y2 - y1), (320, 320))
            self.assertTrue(0 <= x1 < x2 <= 768 and 0 <= y1 < y2 <= 1024)

    def test_draws_every_feasible_position_when_budget_exceeds_population(self):
        boxes = random_windows((3, 4, 3), side=2, budget=32, seed=19, image_name="tiny.jpg")
        self.assertCountEqual(boxes, [(x, y, x + 2, y + 2) for y in range(2) for x in range(3)])


class Stage2ControlTests(unittest.TestCase):
    def setUp(self):
        stage2_path = Path(__file__).resolve().parents[1] / "configs/stage2.json"
        self.cfg = dict(crop_side=96, budgets=[2, 3, 32], overlap=0.2,
                        stage2=json.loads(stage2_path.read_text(encoding="utf-8")))
        self.image = np.zeros((220, 360, 3), np.uint8)
        self.image[8:15, 6:13] = (150, 160, 250)
        self.image[27:32, 25:30] = (210, 190, 120)
        self.image[100:108, 220:228] = (180, 115, 191)
        self.image[180:185, 350:357] = (205, 245, 155)

    def test_native_mode_matches_existing_stage2_geometry(self):
        _, expected, _, count = residual_detect(self.image, lambda image: [], None, self.cfg["stage2"])
        actual, timing = windows_for("EN", self.image, [], {}, self.cfg, "a.jpg")
        self.assertEqual(actual, expected)
        self.assertEqual(timing["candidate_count"], count)
        self.assertGreater(count, 1)
        for key in ("background_ms", "residual_ms", "threshold_ms", "resize_ms", "select_ms"):
            self.assertGreaterEqual(timing[key], 0)

    def test_matched_mode_keeps_valid_distinct_windows_after_recenter(self):
        cfg = dict(self.cfg, budgets=[1, 3])
        actual, timing = windows_for("E", self.image, [], {}, cfg, "a.jpg")
        self.assertEqual(len(actual), 3)
        self.assertEqual(len(set(actual)), len(actual))
        self.assertEqual(timing["candidate_count"], 4)
        prefix, _ = windows_for("E", self.image, [], {}, dict(cfg, budgets=[1]), "a.jpg")
        self.assertEqual(actual[:1], prefix)
        for x1, y1, x2, y2 in actual:
            self.assertEqual((x2 - x1, y2 - y1), (96, 96))
            self.assertTrue(0 <= x1 < x2 <= 360 and 0 <= y1 < y2 <= 220)

    def test_no_crops_for_full_image_controls(self):
        for method in ("A", "B"):
            actual, timing = windows_for(method, self.image, [], {}, self.cfg, "a.jpg")
            self.assertEqual(actual, [])
            self.assertTrue(all(value == 0 for value in timing.values()))


if __name__ == "__main__":
    unittest.main()
