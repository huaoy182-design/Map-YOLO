"""适配器单元测试，使用框架的真实结果类型，替换模型以支持离线运行。"""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from sahi.prediction import ObjectPrediction
from ultralytics.engine.results import Results

from map_yolo.detectors import InferenceBatch, build_detector


class DetectorTests(unittest.TestCase):
    def setUp(self):
        # 三个通道取不同值，能检出意外颠倒红蓝通道的错误。
        self.bgr = np.full((16, 32, 3), (15, 60, 150), dtype=np.uint8)
        self.weights = Path("models/yolo26n.pt")
        self.options = {"iou": 0.6, "max_det": 15, "agnostic_nms": False}

    @patch("map_yolo.detectors.YOLO")
    def test_full_serializes_boxes_and_passes_common_options(self, yolo):
        model = yolo.return_value
        result = Results(
            self.bgr, "sample.png", {2: "car"},
            boxes=torch.tensor([[2, 3, 12, 15, 0.875, 2]], dtype=torch.float32),
        )
        model.predict.return_value = [result]
        predict = build_detector("full", self.weights, "cpu", 320, 0.2, options=self.options)
        self.assertEqual(predict(self.bgr), [{"xyxy": [2, 3, 12, 15], "class_id": 2, "confidence": 0.875}])
        model.predict.assert_called_once_with(
            source=self.bgr, device="cpu", imgsz=320, conf=0.2, verbose=False, **self.options
        )

        # 第二张图没有候选框，结果应为空列表，而且模型只加载过一次。
        model.predict.return_value = [Results(self.bgr, "empty.png", {2: "car"}, boxes=torch.empty((0, 6)))]
        self.assertEqual(predict(self.bgr), [])
        yolo.assert_called_once_with(str(self.weights), task="detect")

    @patch("map_yolo.detectors.get_sliced_prediction")
    @patch("map_yolo.detectors.AutoDetectionModel.from_pretrained")
    def test_sahi_uses_rgb_and_original_coordinates(self, load_model, sliced_predict):
        # 模拟 SAHI 已经平移坐标后的结果，检验适配器是否引入第二次偏移。
        local = ObjectPrediction(bbox=[2, 3, 8, 12], category_id=2, score=0.75, shift_amount=[10, 3])
        sliced_predict.return_value = SimpleNamespace(object_prediction_list=[local.get_shifted_object_prediction()])
        slicing = {"slice_width": 16, "slice_height": 16, "perform_standard_pred": False, "batch_size": 2}
        load_model.return_value.model.overrides = {"task": "detect"}
        predict = build_detector("sahi", self.weights, "cpu", 320, 0.2, slicing, options=self.options)
        self.assertEqual(predict(self.bgr), [{"xyxy": [12, 6, 18, 15], "class_id": 2, "confidence": 0.75}])
        load_model.assert_called_once_with(
            model_type="ultralytics", model_path=str(self.weights),
            device="cpu", image_size=320, confidence_threshold=0.2,
        )
        args = sliced_predict.call_args.kwargs
        np.testing.assert_array_equal(args["image"][0, 0], (150, 60, 15))
        self.assertIs(args["detection_model"], load_model.return_value)
        self.assertEqual(load_model.return_value.model.overrides, {"task": "detect", **self.options})
        self.assertTrue(args["force_postprocess_type"])
        for key, value in slicing.items():
            self.assertEqual(args[key], value)

    def test_unknown_mode(self):
        with self.assertRaisesRegex(ValueError, "full.*sahi"):
            build_detector("typo", self.weights, "cpu", 320, 0.2)

    @patch("map_yolo.detectors.AutoDetectionModel.from_pretrained")
    def test_sahi_records_profile_on_underlying_yolo_even_for_empty_boxes(self, load_model):
        recorded = []
        build_detector("sahi", self.weights, "cpu", 320, 0.2, record_batch=recorded.append)
        event, callback = load_model.return_value.model.add_callback.call_args.args
        self.assertEqual(event, "on_predict_batch_end")
        empty = Results(self.bgr, "empty.png", {}, boxes=torch.empty((0, 6)), speed={"inference": 1.25})
        callback(SimpleNamespace(results=[empty, empty], device=torch.device("cpu")))
        self.assertEqual(recorded, [InferenceBatch(2, 2.5, "cpu")])
