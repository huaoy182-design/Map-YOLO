"""实验记录测试。只用临时目录和构造的像素检验 I/O 与统计行为。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch

from map_yolo.experiment import measure, read_bgr, run_mode, summarize
from map_yolo.detectors import InferenceBatch


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)
        self.image = self.folder / "中文样本.png"
        self.pixels = np.full((48, 64, 3), (12, 34, 56), dtype=np.uint8)
        ok, data = cv2.imencode(".png", self.pixels)
        self.assertTrue(ok)
        data.tofile(self.image)

    def test_read_bgr_preserves_pixels_at_unicode_path(self):
        np.testing.assert_array_equal(read_bgr(self.image), self.pixels)

    def test_read_bgr_rejects_empty_and_invalid_files(self):
        for contents in (b"", b"bad png"):
            with self.subTest(contents=contents):
                self.image.write_bytes(contents)
                with self.assertRaises(ValueError):
                    read_bgr(self.image)
        self.image.unlink()
        with self.assertRaises(FileNotFoundError):
            read_bgr(self.image)

    @patch("map_yolo.experiment.time.perf_counter_ns", side_effect=[0, 2_500_000, 4_000_000, 7_500_000])
    def test_cpu_timing_and_summary_include_empty_detections(self, _clock):
        # 使计时器返回已知的纳秒数，检查毫秒转换、空检测统计和 CPU 显存标记。
        batches = [InferenceBatch(50, 100.0, "cpu")]  # 先放入预热数据，必须被清掉。

        def predict(_image):
            batches.extend([InferenceBatch(2, 0.5, "cpu"), InferenceBatch(1, 1.0, "cpu")])
            return []

        _, first = measure(self.image, predict, None, batches)
        _, second = measure(self.image, predict, None, batches)
        self.assertEqual((first["height"], first["width"], first["e2e_ms"]), (48, 64, 2.5))
        self.assertEqual((first["model_inputs"], first["model_batches"]), (3, 2))
        self.assertEqual(
            summarize([first, second]),
            dict(
                repeats=2, mean_ms=3.0, median_ms=3.0, min_ms=2.5, max_ms=3.5, mean_inference_ms=1.5,
                max_peak_allocated_mib=None, max_peak_reserved_mib=None, detection_counts=[0, 0],
            ),
        )

    def test_cuda_timing_waits_before_start_and_before_stop(self):
        gpu = torch.device("cuda:0")
        order = []
        batches = []

        def predict(_frame):
            order.append("predict")
            batches.append(InferenceBatch(1, 0.5, "cuda:0"))
            return []

        def clock():
            order.append("clock")
            return len(order) * 1_000_000

        with patch.object(torch.cuda, "synchronize", side_effect=lambda _: order.append("sync")) as sync, \
             patch.object(torch.cuda, "reset_peak_memory_stats", side_effect=lambda _: order.append("reset")), \
             patch.object(torch.cuda, "max_memory_allocated", return_value=2**20), \
             patch.object(torch.cuda, "max_memory_reserved", return_value=2**21), \
             patch("map_yolo.experiment.time.perf_counter_ns", side_effect=clock):
            _, record = measure(self.image, predict, gpu, batches)
        self.assertEqual(order, ["sync", "reset", "clock", "predict", "sync", "clock"])
        self.assertEqual([call.args for call in sync.call_args_list], [(gpu,), (gpu,)])
        self.assertEqual((record["peak_allocated_mib"], record["peak_reserved_mib"]), (1, 2))

    @patch("map_yolo.experiment.build_detector")
    def test_run_mode_saves_recorded_repeats_and_overlay(self, build_detector):
        # 模拟预热时无框、两次计时推理时各有一框，检查预热是否混入日志。
        boxes = [{"xyxy": [2.5, 8, 30, 40], "class_id": 2, "confidence": 0.75}]
        predict = Mock()

        def build(**kwargs):
            # 模拟框架回调，检测结果和计时仍走被测逻辑。
            def detect(_frame):
                kwargs["record_batch"](InferenceBatch(1, 0.1, "cpu"))
                return [] if predict.call_count == 1 else boxes
            predict.side_effect = detect
            return predict

        build_detector.side_effect = build
        target = self.folder / "full"
        cfg = dict(
            seed=42, device="cpu", weights="unused.pt", imgsz=320, conf=0.25, slicing={},
            images=[str(self.image)], prediction={"iou": 0.6, "max_det": 15, "agnostic_nms": False},
            warmup=1, repeats=2,
        )
        run_mode(cfg, "full", target)
        self.assertEqual(predict.call_count, 3)
        records = [json.loads(line) for line in (target / "predictions.jsonl").read_text("utf-8").splitlines()]
        self.assertEqual([r["repeat"] for r in records], [1, 2])
        for record in records:
            self.assertEqual(record["image"], str(self.image))
            self.assertEqual(record["mode"], "full")
            self.assertEqual(record["detections"], boxes)
            self.assertEqual((record["slice_count"], record["standard_passes"]), (0, 1))
            self.assertIsNone(record["peak_allocated_mib"])
            self.assertIsNone(record["peak_reserved_mib"])
        summary, = json.loads((target / "summary.json").read_text("utf-8"))
        self.assertEqual(summary["detection_counts"], [1, 1])
        self.assertEqual(summary["mean_ms"], sum(r["e2e_ms"] for r in records) / 2)
        overlay = read_bgr(target / "000.png")
        self.assertEqual(overlay.shape, self.pixels.shape)
        self.assertTrue(np.any(overlay != self.pixels))
        np.testing.assert_array_equal(read_bgr(self.image), self.pixels)
