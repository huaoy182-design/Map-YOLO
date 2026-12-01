"""无模型单测，覆盖排序、尺度、窗口边界和相邻抑制。"""

import math
import unittest

import numpy as np

from map_yolo.ranked_regions import propose_regions


class RankedRegionsTests(unittest.TestCase):
    def test_area_and_response_have_independent_ordering(self):
        mask = np.zeros((16, 24), np.uint8)
        mask[1:3, 1:3] = 255
        mask[10, 15] = 255
        response = np.zeros(mask.shape, np.float32)
        response[1:3, 1:3] = 2
        response[10, 15] = 10
        response[0, 0] = 500  # 非候选响应不应改变排序。
        cfg = dict(min_area=1, crop_size=4, imgsz=24)
        area = propose_regions(mask, response, mask.shape, cfg)
        mean = propose_regions(mask, response, mask.shape, dict(cfg, ranking="response"))
        self.assertEqual([row["source_box"] for row in area], [(1, 1, 3, 3), (15, 10, 16, 11)])
        self.assertEqual([row["source_box"] for row in mean], [(15, 10, 16, 11), (1, 1, 3, 3)])
        self.assertEqual([row["score"] for row in mean], [10, 2])

    def test_projection_preserves_anisotropic_dimensions_and_clamps_window(self):
        mask = np.zeros((4, 8), np.uint8)
        mask[-1, -1] = 255
        result, = propose_regions(mask, mask, (12, 16, 3), dict(min_area=1, crop_size=7, imgsz=16))
        self.assertEqual(result["source_box"], (14, 9, 16, 12))
        self.assertEqual(result["box"], (9, 5, 16, 12))
        self.assertAlmostEqual(result["effective_px"], math.sqrt(6))

    def test_merge_uses_transitive_neighboring_original_components(self):
        mask = np.zeros((16, 20), np.uint8)
        mask[5, (1, 4, 7)] = 255
        mask[10:13, 8:11] = 255  # 超过单连通域最大面积。
        cfg = dict(min_area=1, max_area=2, merge_gap=2, crop_size=3, ranking="response")
        merged, = propose_regions(mask, mask, mask.shape, cfg)
        self.assertEqual(merged["source_box"], (1, 5, 8, 6))
        self.assertEqual(merged["foreground_area"], 3)
        self.assertEqual(merged["score"], 255)
        separate = propose_regions(mask, mask, mask.shape, dict(cfg, merge_gap=None))
        self.assertEqual(len(separate), 3)

    def test_adaptive_sides_use_effective_scale_and_fit_original(self):
        mask = np.zeros((10, 24), np.uint8)
        mask[1, 1] = 255
        mask[4:6, 6:8] = 255
        mask[5:9, 17:21] = 255
        cfg = dict(min_area=1, imgsz=24, crop_size="adaptive", scale_breaks=[2, 4], adaptive_sizes=[3, 6, 12])
        ranked = propose_regions(mask, mask, mask.shape, cfg)
        self.assertEqual([row["effective_px"] for row in ranked], [4, 2, 1])
        self.assertEqual([row["crop_side"] for row in ranked], [12, 6, 3])
        x1, y1, x2, y2 = ranked[0]["box"]
        self.assertEqual((x2 - x1, y2 - y1), (12, 10))

    def test_suppression_keeps_scanning_until_budget(self):
        mask = np.zeros((25, 40), np.uint8)
        mask[10, (10, 12, 30)] = 255
        cfg = dict(min_area=1, merge_gap=None, crop_size=8, max_regions=2)
        unfiltered = propose_regions(mask, mask, mask.shape, cfg)
        suppressed = propose_regions(mask, mask, mask.shape, dict(cfg, crop_iou=0.5))
        self.assertEqual([row["source_box"][0] for row in unfiltered], [10, 12])
        self.assertEqual([row["source_box"][0] for row in suppressed], [10, 30])

    def test_identical_edge_windows_are_counted_once_and_empty_is_valid(self):
        mask = np.zeros((8, 12), np.uint8)
        cfg = dict(min_area=1, merge_gap=None, crop_size=6)
        self.assertEqual(propose_regions(mask, mask, mask.shape, cfg), [])
        mask[1, (0, 2)] = 255
        result, = propose_regions(mask, mask, mask.shape, cfg)
        self.assertEqual(result["box"], (0, 0, 6, 6))


if __name__ == "__main__":
    unittest.main()
