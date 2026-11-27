"""检查残差范围、不同差异定义和固定或自适应阈值。"""

import unittest

import numpy as np

from map_yolo.residual import compute_residual, threshold_residual


class ResidualTests(unittest.TestCase):
    def test_gray_absolute_difference_avoids_unsigned_wrap(self):
        image = np.array([[[30, 30, 30], [255, 255, 255], [15, 15, 15]]], dtype=np.uint8)
        background = np.array([[[70, 70, 70], [0, 0, 0], [15, 15, 15]]], dtype=np.uint8)
        result = compute_residual(image, background, color_space="gray")
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, [[40, 255, 0]])

    def test_rgb_uses_largest_channel_difference(self):
        image = np.array([[[200, 5, 20], [10, 40, 120]]], dtype=np.uint8)
        background = np.array([[[50, 60, 10], [20, 60, 250]]], dtype=np.uint8)
        result = compute_residual(image, background, color_space="rgb")
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, [[150, 130]])

    def test_gradient_detects_an_edge_and_ignores_constant_difference(self):
        image = np.zeros((7, 11, 3), dtype=np.uint8)
        image[:, 5:] = 255
        background = np.zeros_like(image)
        result = compute_residual(image, background, color_space="gradient")
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result > 0, np.tile([False] * 4 + [True] * 2 + [False] * 5, (7, 1)))
        np.testing.assert_allclose(result[:, 4:6], 255 / np.sqrt(2), atol=1e-4)
        np.testing.assert_array_equal(compute_residual(np.full_like(image, 50), background, color_space="gradient"), 0)

    def test_fixed_threshold_excludes_equality(self):
        residual = np.array([[0, 19, 20, 20.5, 255]], dtype=np.float32)
        mask = threshold_residual(residual, threshold=20)
        self.assertEqual(mask.dtype, np.uint8)
        np.testing.assert_array_equal(mask, [[0, 0, 0, 255, 255]])

    def test_adaptive_threshold_uses_local_mean(self):
        residual = np.full((9, 10), 25, dtype=np.float32)
        residual[:, 5:] = 50
        residual[4, 1] += 20
        residual[4, 8] += 20
        mask = threshold_residual(residual, method="adaptive", adaptive_block_size=3, adaptive_offset=10)
        expected = np.zeros_like(mask)
        expected[4, 1] = expected[4, 8] = 255
        np.testing.assert_array_equal(mask, expected)

    def test_invalid_inputs(self):
        image = np.zeros((2, 3, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            compute_residual(image, image[:1])
        with self.assertRaises(ValueError):
            compute_residual(image, image, color_space="bad")
        residual = np.zeros((2, 3), dtype=np.float32)
        for kwargs in ({"method": "bad"}, {"threshold": 300}, {"adaptive_block_size": 4}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                threshold_residual(residual, **kwargs)
        with self.assertRaises(ValueError):
            threshold_residual(np.array([[float("nan")]], dtype=np.float32))
