"""检验不整除池化、点回映、无信号和掩码衰减。"""

import unittest

import numpy as np

from map_yolo.multires_sampling import pool_feature, resize_rgb, select_windows


class MultiResolutionSamplingTest(unittest.TestCase):
    def test_uneven_bins_pool_own_pixels(self):
        a = np.arange(15, dtype=np.uint8).reshape(3, 5)
        np.testing.assert_array_equal(pool_feature(a, (2, 2), "max"), [[1, 4], [11, 14]])
        np.testing.assert_allclose(pool_feature(a, (2, 2), "average"), [[.5, 3], [8, 10.5]])
        np.testing.assert_allclose(pool_feature(a, (2, 2), "topk", k=3), [[.5, 3], [9, 13]])
        np.testing.assert_array_equal(pool_feature(a, (2, 2), "maxmin"), [[1, 2], [6, 7]])

    def test_rgb_does_not_invent_higher_resolution(self):
        image = np.zeros((101, 203, 3), np.uint8)
        self.assertIs(resize_rgb(image, 3200, "area"), image)
        self.assertEqual(resize_rgb(image, 100, "gaussian").shape, (50, 100, 3))

    def test_response_spatial_mapping_and_weak_suppression(self):
        a = np.zeros((10, 20), np.float32)
        settings = dict(limit=2, side=40, cell=10, suppress_iou=.2)
        self.assertEqual(select_windows(a, (100, 200), **settings), ([], 0))
        a[0, 0], a[-1, -1] = 10, 8
        original, _ = select_windows(a, (100, 200), **settings)
        self.assertEqual(original, [(0, 0, 40, 40), (160, 60, 200, 100)])
        mask = np.zeros((100, 200), bool)
        mask[:10, :10] = True
        updated, candidates = select_windows(a, (100, 200), soft_mask=mask, **settings)
        self.assertEqual(updated, original[::-1])
        self.assertEqual(candidates, 2)
