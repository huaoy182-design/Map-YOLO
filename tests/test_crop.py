"""验证非整数缩放、贴边裁剪、检测回映和面积去重。"""

import unittest

import numpy as np

from map_yolo.crop import crop_image, map_regions, restore_predictions, sum_area, union_area


class CropTests(unittest.TestCase):
    def test_uses_distinct_ratios_and_rounds_outwards(self):
        self.assertEqual(map_regions([(1, 1, 4, 3)], (3, 5), (7, 12),
                                     padding=0, min_side=1), [(2, 2, 10, 7)])

    def test_minimum_size_at_boundary_and_clipping(self):
        boxes = map_regions([(4, 2, 5, 3)], (3, 5), (7, 12), padding=1, min_side=6)
        self.assertEqual(boxes, [(6, 1, 12, 7)])
        image = np.arange(7 * 12).reshape(7, 12)
        np.testing.assert_array_equal(crop_image(image, boxes[0]), image[1:, 6:])
        pred = dict(xyxy=[-1, 1, 7, 8], confidence=0.8, class_id=19)
        self.assertEqual(restore_predictions([pred], boxes[0]), [{**pred, "xyxy": [6, 2, 12, 7]}])

    def test_area_does_not_count_overlap_twice(self):
        boxes = [(0, 0, 4, 4), (2, 2, 6, 6), (8, 8, 9, 9)]
        self.assertEqual(sum_area(boxes), 33)
        self.assertEqual(union_area(boxes), 29)
        self.assertEqual(union_area([]), 0)
