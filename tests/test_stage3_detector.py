"""验证批量检测返回顺序和裁剪坐标回映。"""

import unittest

import numpy as np

from map_yolo.stage3_detector import predict_windows, tiny_predictions


class BatchCropTests(unittest.TestCase):
    def test_packed_windows_preserve_source_order_and_location(self):
        frame = np.zeros((12, 15, 3), dtype=np.uint8)
        windows = [(1, 2, 5, 6), (8, 3, 12, 7), (10, 7, 14, 11)]

        class Detector:
            def __init__(self):
                self.batch_sizes = []

            def predict(self, images):
                self.batch_sizes.append(len(images))
                return [[dict(xyxy=[0, 0, 2, 3], class_id=1, confidence=0.4)] for _ in images]

        detector = Detector()
        restored = list(predict_windows(frame, windows, detector, batch_size=2))
        self.assertEqual(detector.batch_sizes, [2, 1])
        self.assertEqual([row[0]["xyxy"] for row in restored], [[1, 2, 3, 5], [8, 3, 10, 6], [10, 7, 12, 10]])

    def test_gate_uses_640_effective_size_and_excludes_exact_boundary(self):
        smaller = dict(xyxy=[10, 10, 30, 30])
        boundary = dict(xyxy=[0, 0, 24, 24])
        self.assertEqual(tiny_predictions([smaller, boundary], (960, 1280), 640, 12), [smaller])
