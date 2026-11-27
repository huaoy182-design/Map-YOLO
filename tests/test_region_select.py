"""用小掩膜检查候选框边界、连通域面积、合并与优先级。"""

import unittest

import numpy as np

from map_yolo.region_select import select_regions


class RegionTests(unittest.TestCase):
    def test_area_uses_foreground_count_and_keeps_image_boundary(self):
        mask = np.zeros((12, 18), dtype=np.uint8)
        mask[0, 0] = 255
        mask[2:7, 1:6] = 255
        mask[8:12, 17] = 255
        mask[8, 14:17] = 255
        # 右下角 L 形框面积 4×4，但仅含 7 个前景像素。
        self.assertEqual(select_regions(mask, min_area=2, max_area=7), [(14, 8, 18, 12)])

    def test_diagonally_touching_pixels_are_connected(self):
        mask = np.zeros((6, 9), dtype=np.uint8)
        mask[1, 2] = 255
        mask[2, 3] = 255
        self.assertEqual(select_regions(mask, min_area=2), [(2, 1, 4, 3)])

    def test_merge_gap_transitively_merges_adjacent_boxes(self):
        mask = np.zeros((9, 16), dtype=np.uint8)
        mask[4:6, [2, 5, 8, 13]] = 255
        self.assertEqual(select_regions(mask, min_area=2, merge_gap=1), [
            (2, 4, 3, 6), (5, 4, 6, 6), (8, 4, 9, 6), (13, 4, 14, 6),
        ])
        self.assertEqual(select_regions(mask, min_area=2, merge_gap=2), [(2, 4, 9, 6), (13, 4, 14, 6)])

    def test_cap_ranks_by_foreground_count_then_coordinates(self):
        mask = np.zeros((14, 18), dtype=np.uint8)
        mask[2:4, 3] = 255
        mask[2:4, 7] = 255
        mask[8:11, 0:2] = 255
        self.assertEqual(select_regions(mask, min_area=2, max_regions=2), [(0, 8, 2, 11), (3, 2, 4, 4)])
        self.assertEqual(select_regions(mask, min_area=2, merge_gap=3, max_regions=2), [(0, 8, 2, 11), (3, 2, 8, 4)])

    def test_empty_result_and_invalid_parameters(self):
        mask = np.zeros((13, 17), dtype=np.uint8)
        self.assertEqual(select_regions(mask), [])
        for kwargs in ({"min_area": 0}, {"max_area": 1}, {"merge_gap": -1}, {"max_regions": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                select_regions(mask, **kwargs)
        with self.assertRaises(ValueError):
            select_regions(mask != 0)
