"""逐项验证滤波、残差、融合、局部阈值及最大池化。"""

import unittest

import cv2
import numpy as np

from map_yolo.background import estimate_background
from map_yolo.multiscale_residual import _threshold, make_response, max_pool_response
from map_yolo.residual import compute_residual


DEFAULT = dict(analysis_long_side=640, processing_order="downscale_first", background="median",
               kernels=[3], color_space="rgb", fusion="max", threshold_method="fixed",
               threshold_floor=20, threshold_window=3, threshold_offset=5, threshold_factor=2)


class ResidualTests(unittest.TestCase):
    def test_median_and_gaussian_each_combine_multiple_scales_exactly(self):
        image = np.random.default_rng(42).integers(0, 256, size=(19, 24, 3), dtype=np.uint8)
        for method in ("median", "gaussian"):
            with self.subTest(method=method):
                single = [
                    compute_residual(image, estimate_background(image, method=method, ksize=k),
                                     color_space="rgb")
                    for k in (3, 5)
                ]
                for fusion, expected in (("max", np.maximum(*single)),
                                         ("mean", (single[0] + single[1]) / 2)):
                    cfg = {**DEFAULT, "background": method, "kernels": [3, 5], "fusion": fusion}
                    surface, mask, timing = make_response(image, cfg)
                    np.testing.assert_array_equal(surface, expected)
                    np.testing.assert_array_equal(mask, 255 * (expected > 20))
                    self.assertEqual(surface.dtype, np.float32)
                    self.assertEqual(mask.dtype, np.uint8)
                    self.assertEqual(set(timing), {"background_ms", "residual_ms", "threshold_ms", "resize_ms"})
                    self.assertTrue(all(val >= 0 for val in timing.values()))

    def test_tophat_and_blackhat_find_different_signs_of_contrast(self):
        image = np.full((13, 13, 3), 100, dtype=np.uint8)
        image[3, 3], image[9, 9] = 210, 30
        for method, bright, dark in (("tophat", 110, 0), ("blackhat", 0, 70), ("topblackhat", 110, 70)):
            with self.subTest(method=method):
                score, _, _ = make_response(image, {**DEFAULT, "background": method})
                self.assertEqual(score[3, 3], bright)
                self.assertEqual(score[9, 9], dark)
                self.assertEqual(score[6, 6], 0)

    def test_each_color_space_uses_existing_single_scale_residual(self):
        image = np.random.default_rng(4).integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
        scaled = cv2.resize(image, (8, 6), interpolation=cv2.INTER_AREA)
        smoothed = estimate_background(scaled, method="median", ksize=3)
        for color in ("gray", "rgb", "gradient"):
            with self.subTest(color=color):
                cfg = {**DEFAULT, "analysis_long_side": 8, "color_space": color}
                score, _, _ = make_response(image, cfg)
                reference = compute_residual(scaled, smoothed, color_space=color)
                # Sobel 幅值在 OpenCV 的不同向量对齐路径可相差约一个 float32 ULP。
                if color == "gradient":
                    np.testing.assert_allclose(score, reference, rtol=1e-6, atol=1e-6)
                else:
                    np.testing.assert_array_equal(score, reference)

    def test_exact_max_pool_uses_each_block_once_at_uneven_boundaries(self):
        response = np.arange(35, dtype=np.float32).reshape(5, 7)
        response[2, 4] = 250
        np.testing.assert_array_equal(max_pool_response(response, (2, 3)), [[8, 10, 13], [29, 31, 250]])
        with self.assertRaises(ValueError):
            max_pool_response(response, (6, 3))

    def test_max_pool_after_full_resolution_preserves_single_pixel_contrast(self):
        image = np.full((8, 8, 3), 100, dtype=np.uint8)
        image[0, 0] = 255
        cfg = {**DEFAULT, "analysis_long_side": 4, "threshold_floor": 100}
        early, early_mask, _ = make_response(image, cfg)
        late, late_mask, _ = make_response(image, {**cfg, "processing_order": "full_then_pool"})
        self.assertEqual(early[0, 0], 39)
        self.assertEqual(late[0, 0], 155)
        self.assertFalse(early_mask.any())
        self.assertEqual(late_mask[0, 0], 255)

    def test_local_mean_and_std_are_distinct(self):
        response = np.zeros((5, 5), np.float32)
        response[2, 2] = 100
        self.assertTrue(_threshold(response, "local_mean", 0, 3, 0, 3)[2, 2])
        # 中心均值为 100/9，三倍总体标准差加均值超过 100。
        self.assertFalse(_threshold(response, "local_std", 0, 3, 0, 3)[2, 2])

    def test_exact_local_mad_uses_each_block_median_and_handles_partial_edge(self):
        values = np.array([[2, 3, 3, 20], [3, 4, 13, 40], [5, 7, 8, 50]], dtype=np.float32)
        selected = _threshold(values, "local_mad", 0, 3, 3, 1)
        # 左块中位数 4、MAD 1；右侧窄块中位数 40、MAD 10。
        expected = np.array([[False, False, False, False],
                             [False, False, True, False],
                             [False, False, False, False]], dtype=bool)
        np.testing.assert_array_equal(selected, expected)

    def test_invalid_configuration_fails_before_processing(self):
        data = np.zeros((9, 9, 3), dtype=np.uint8)
        for settings in ({"kernels": [4]}, {"kernels": [3, 3]}, {"analysis_long_side": 0},
                         {"threshold_floor": 256}, {"threshold_method": "unknown"}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                make_response(data, {**DEFAULT, **settings})
