"""给定位与合并提供已知答案。只替换神经网络的输出，实际执行库的坐标转换。"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sahi.models.ultralytics import UltralyticsDetectionModel
from ultralytics.engine.results import Results
from ultralytics.models.yolo.detect import DetectionPredictor

from map_yolo.detectors import build_detector


class TileYolo:
    """根据切片左上角的像素，返回预先指定的本地预测框。"""

    names = {14: "bird", 19: "cow"}

    def __init__(self, local_boxes):
        self.overrides = {"task": "detect"}
        self.local_boxes = local_boxes
        self.batches = []

    def __call__(self, images_bgr, **_options):
        results = []
        origins = []
        for image in images_bgr:
            x, _, y = image[0, 0].tolist()
            origins.append((x, y))
            rows = self.local_boxes.get((x, y), [])
            boxes = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
            results.append(Results(image, "tile.png", self.names, boxes=boxes))
        self.batches.append(origins)
        return results


class GeometryTests(unittest.TestCase):
    def predict_tiles(self, local_boxes, *, class_agnostic=False):
        # 蓝色编码 x 坐标，红色编码 y 坐标，读第一个像素便能知道切片的位置。
        bgr = np.empty((92, 120, 3), dtype=np.uint8)
        bgr[:, :, 0] = np.arange(120)
        bgr[:, :, 1] = 127
        bgr[:, :, 2] = np.arange(92)[:, None]

        fake_yolo = TileYolo(local_boxes)
        model = UltralyticsDetectionModel(
            model=fake_yolo,
            device="cpu",
            confidence_threshold=0.25,
            category_mapping={str(key): name for key, name in fake_yolo.names.items()},
        )
        slicing = {
            "slice_width": 72,
            "slice_height": 56,
            "overlap_width_ratio": 0.25,
            "overlap_height_ratio": 0.25,
            "batch_size": 2,
            "perform_standard_pred": False,
            "postprocess_type": "GREEDYNMM",
            "postprocess_match_metric": "IOS",
            "postprocess_match_threshold": 0.5,
            "postprocess_class_agnostic": class_agnostic,
        }
        with patch("map_yolo.detectors.AutoDetectionModel.from_pretrained", return_value=model):
            predict = build_detector("sahi", "unused.pt", "cpu", 640, 0.25, slicing=slicing)
        detections = predict(bgr)
        # 右边、底边的最后一片贴住原图边缘，纵横偏移不相等，可检出 x/y 颠倒。
        self.assertEqual(fake_yolo.batches, [[(0, 0), (48, 0)], [(0, 36), (48, 36)]])
        return detections

    @patch("map_yolo.detectors.YOLO")
    def test_full_undoes_letterbox_and_clips_to_image(self, yolo):
        # 40×80 原图缩放 2 倍，图上下各填充 40 像素，得到 160×160 网络输入。
        image = np.zeros((40, 80, 3), dtype=np.uint8)
        network_input = torch.empty((1, 3, 160, 160))
        padded_boxes = torch.tensor([[12, 38, 168, 124, 0.875, 19]], dtype=torch.float32)
        predictor = SimpleNamespace(model=SimpleNamespace(names={19: "cow"}))
        result = DetectionPredictor.construct_result(predictor, padded_boxes, network_input, image, "image.png")
        yolo.return_value.predict.return_value = [result]
        predict = build_detector("full", "unused.pt", "cpu", 160, 0.25)
        self.assertEqual(predict(image), [{"xyxy": [6, 0, 80, 40], "class_id": 19, "confidence": 0.875}])

    def test_tile_offsets_preserve_right_and_bottom_boundaries(self):
        boxes = {
            (48, 0): [(3.5, 1.25, 9, 7, 0.75, 14)],
            (48, 36): [(62, 49, 72, 56, 0.875, 19)],
        }
        self.assertCountEqual(self.predict_tiles(boxes), [
            {"xyxy": [51.5, 1.25, 57, 7], "class_id": 14, "confidence": 0.75},
            {"xyxy": [110, 85, 120, 92], "class_id": 19, "confidence": 0.875},
        ])

    def test_greedynmm_merges_overlap_and_respects_classes(self):
        boxes = {
            (0, 0): [(50, 14, 70, 30, 0.875, 19)],
            (48, 0): [(4, 12, 24, 27, 0.75, 19), (2, 14, 22, 30, 0.625, 14)],
            (0, 36): [(5, 9, 17, 22, 0.5, 19)],
        }
        merged_cows = [
            {"xyxy": [50, 12, 72, 30], "class_id": 19, "confidence": 0.875},
            {"xyxy": [5, 45, 17, 58], "class_id": 19, "confidence": 0.5},
        ]
        # 两个同类框的合并结果取外接框和最高置信度，另一个类别默认独立保留。
        self.assertCountEqual(self.predict_tiles(boxes), [
            *merged_cows,
            {"xyxy": [50, 14, 70, 30], "class_id": 14, "confidence": 0.625},
        ])
        self.assertCountEqual(self.predict_tiles(boxes, class_agnostic=True), merged_cows)
