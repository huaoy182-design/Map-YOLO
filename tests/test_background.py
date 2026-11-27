"""用已知强度的小图验证背景估计，运行时不加载 YOLO。"""

import unittest

import numpy as np

from map_yolo.background import estimate_background


class BackgroundTests(unittest.TestCase):
    def test_gaussian_smooths_an_impulse(self):
        image = np.full((11, 15, 3), 40, dtype=np.uint8)
        image[5, 7] = 255
        before = image.copy()
        result = estimate_background(image, method="gaussian", ksize=5, gaussian_sigma=1.0)
        self.assertEqual(result.shape, image.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(result[5, 7, 0], result[5, 8, 0])
        self.assertGreater(result[5, 8, 0], 40)
        self.assertLess(result[5, 7, 0], 255)
        np.testing.assert_array_equal(image, before)

    def test_median_removes_isolated_bright_and_dark_pixels(self):
        image = np.full((9, 11, 3), 80, dtype=np.uint8)
        image[2, 3] = 255
        image[5, 8] = 0
        np.testing.assert_array_equal(estimate_background(image, method="median", ksize=5), np.full_like(image, 80))

    def test_open_removes_bright_and_close_fills_dark(self):
        image = np.full((9, 11, 3), 80, dtype=np.uint8)
        image[2, 3] = 255
        image[5, 8] = 0
        opened = estimate_background(image, method="morphology", ksize=3, morph_operation="open")
        closed = estimate_background(image, method="morphology", ksize=3, morph_operation="close")
        self.assertEqual((opened[2, 3, 0], opened[5, 8, 0]), (80, 0))
        self.assertEqual((closed[2, 3, 0], closed[5, 8, 0]), (255, 80))

    def test_constant_image_and_invalid_parameters(self):
        image = np.array([[[15, 42, 230]]], dtype=np.uint8)
        for method in ("median", "gaussian", "morphology"):
            with self.subTest(method=method):
                np.testing.assert_array_equal(estimate_background(image, method=method), image)
        for kwargs in ({"ksize": 2}, {"method": "bad"}, {"gaussian_sigma": float("nan")}, {"morph_operation": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                estimate_background(image, **kwargs)
        with self.assertRaises(ValueError):
            estimate_background(image[:, :, 0])
