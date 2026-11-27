"""验证可视化文件可读、绘图不会篡改原始像素。"""

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from map_yolo.visualization import detection_image, residual_heatmap, save_png


class VisualizationTests(unittest.TestCase):
    def test_overlay_and_lossless_png_round_trip(self):
        image = np.zeros((32, 32, 3), np.uint8)
        overlay = detection_image(image, [dict(xyxy=[1, 1, 32, 32], class_id=19, confidence=0.5)])
        self.assertFalse(image.any())
        self.assertTrue(overlay.any())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "结果.png"
            save_png(path, overlay)
            np.testing.assert_equal(cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR), overlay)

    def test_heatmap_shape_and_fixed_color_scale(self):
        left = residual_heatmap(np.array([[0, 32]], np.float32))
        right = residual_heatmap(np.array([[32, 255]], np.float32))
        self.assertEqual(left.shape, (1, 2, 3))
        np.testing.assert_equal(left[:, 1], right[:, 0])
