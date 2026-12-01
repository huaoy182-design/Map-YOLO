"""Oracle 的裁剪、配对样本与分数验证。测试全程使用 CPU。"""

import csv
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from map_yolo.oracle import centered_crop, read_target_sample, record_crop
from map_yolo.visdrone import CLASS_NAMES

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_oracle import frozen_inputs, run, sha256


def baseline_row(identity, size, *, category=4):
    """640×320 源图在 640 输入时不改变尺寸，等效边长就是正方形边长。"""
    return dict(annotation_id=identity, image_id=1, category_id=category,
                width_px=size, height_px=size, short_side_px=size, equivalent_side_px=size,
                matched=False, matched_confidence="", matched_iou="",
                ap_matched=False, ap_matched_confidence="", ap_matched_iou="")


class OracleTests(unittest.TestCase):
    def test_sampling_is_unique_reproducible_and_places_exact_edges_in_next_bin(self):
        sizes = [1, 2, 2, 4, 4, 12, 12, 16]
        images = [dict(id=1, file_name="image.jpg", scene_id="s1", width=640, height=320)]
        labels = [dict(id=i, image_id=1, category_id=4, bbox=[i * 17, 10, size, size])
                  for i, size in enumerate(sizes, 1)]
        annotations = dict(images=images, annotations=labels)
        rows = [baseline_row(i, size) for i, size in enumerate(sizes, 1)]
        settings = dict(seed=11, bin_edges=[0, 2, 4, 8, 16], targets_per_bin=1, tiny_threshold=12)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "targets.csv"
            for order in (rows, list(reversed(rows))):
                with csv_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(order)
                samples, bins = read_target_sample(csv_path, annotations, **settings)
                if order is rows:
                    expected = (samples, bins)
                else:
                    self.assertEqual((samples, bins), expected)

        self.assertEqual(len({row["annotation_id"] for row in samples}), 5)
        self.assertEqual([row["bin_lower_px"] for row in samples], [0, 2, 4, 8, 16])
        self.assertEqual([row["tiny"] for row in samples], [True, True, True, False, False])
        self.assertEqual([bucket["available"] for bucket in bins], [1, 2, 2, 2, 1])

    def test_sampling_rejects_duplicate_id_and_category_disagreement(self):
        labels = dict(images=[dict(id=1, file_name="image.jpg", scene_id="s1", width=640, height=320)],
                      annotations=[dict(id=1, image_id=1, category_id=4, bbox=[0, 0, 8, 8])])
        correct = baseline_row(1, 8)
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "targets.csv"
            for rows, reason in (([correct, correct], "重复"), ([baseline_row(1, 8, category=5)], "不一致")):
                with csv_path.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(correct))
                    writer.writeheader()
                    writer.writerows(rows)
                with self.assertRaisesRegex(ValueError, reason):
                    read_target_sample(csv_path, labels, seed=42, bin_edges=[0, 8],
                                       targets_per_bin=1, tiny_threshold=12)

    def test_centered_crop_shifts_at_all_edges_without_shrinking(self):
        self.assertEqual(centered_crop([1, 2, 7, 8], 200, 120, 50), (0, 0, 50, 50))
        self.assertEqual(centered_crop([193, 112, 199, 118], 200, 120, 50), (150, 70, 200, 120))
        self.assertEqual(centered_crop([90, 50, 102, 62], 200, 120, 50), (71, 31, 121, 81))
        self.assertEqual(centered_crop([1, 2, 7, 8], 200, 120, 500), (0, 0, 200, 120))
        with self.assertRaisesRegex(ValueError, "超出原图"):
            centered_crop([-1, 2, 7, 8], 200, 120, 50)

    def test_record_uses_full_target_area_and_strict_score_with_remapped_classes(self):
        # 真值被窗口截断 25%。完美覆盖可见部分的框，其全图 IoU 仍为 0.75。
        target = dict(gt_xyxy=[12, 22, 36, 26], category_id=4)
        crop = (10, 20, 30, 40)
        predictions = [
            dict(xyxy=[2, 2, 26, 6], class_id=3, confidence=0.25),
            dict(xyxy=[2, 2, 20, 6], class_id=2, confidence=0.9),
            dict(xyxy=[22, 2, 26, 6], class_id=3, confidence=0.95),
        ]
        args = dict(imgsz=640, operating_conf=0.25, ap_conf=0.001, match_iou=0.75)
        result = record_crop(target, crop, 20, predictions, **args)
        self.assertEqual(result["target_intersection_over_gt"], 0.75)
        self.assertEqual(result["target_size"]["width_px"], 18 * 32)
        self.assertEqual(result["target_size"]["height_px"], 4 * 32)
        self.assertEqual(result["ap_match"]["xyxy"], [12, 22, 30, 26])
        self.assertEqual(result["ap_match"]["class_id"], 4)
        self.assertEqual(result["ap_match"]["iou"], 0.75)
        self.assertEqual(result["best_any_class_id"], 3)
        self.assertFalse(result["work_matched"])
        self.assertEqual(len(result["detections"]), 2)
        result = record_crop(target, crop, 20, predictions, **{**args, "match_iou": 0.7501})
        self.assertFalse(result["ap_matched"])

    def test_runner_sends_only_cropped_pixels_and_maps_result_back(self):
        frame = np.arange(80 * 100 * 3, dtype=np.uint8).reshape(80, 100, 3)
        sample = dict(image_id=1, image="image.jpg", width=100, height=80, annotation_id=2,
                      category_id=4, gt_xyxy=[60, 30, 64, 34])
        cfg = dict(seed=42, device="cpu", weights="test.pt", imgsz=640, ap_conf=0.001, iou=0.7,
                   max_det=500, operating_conf=0.25, match_iou=0.5, warmup=0, crop_sides=[20])
        labels = dict(ignored_regions=[], image_root="images")

        def build_stub(*_, record_batch, **__):
            def predict(pixels):
                np.testing.assert_array_equal(pixels, frame[22:42, 52:72])
                record_batch(SimpleNamespace(inputs=1, device="cpu", inference_ms=0.125))
                return [dict(xyxy=[8, 8, 12, 12], class_id=3, confidence=0.7)]

            predict.keywords = {"model": SimpleNamespace(names=dict(enumerate(CLASS_NAMES)))}
            return predict

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with patch("run_oracle.read_bgr", return_value=frame), patch("run_oracle.build_detector", side_effect=build_stub):
                self.assertEqual(run(cfg, labels, [sample], output), 1)
            recorded = json.loads((output / "oracle_targets.jsonl").read_text(encoding="utf-8"))

        detail, = recorded["crops"]
        self.assertEqual(detail["crop_xyxy"], [52, 22, 72, 42])
        self.assertEqual(detail["work_match"]["xyxy"], sample["gt_xyxy"])
        self.assertEqual(detail["inference_ms"], 0.125)

    def test_frozen_inputs_refuse_another_checkpoints_or_unselected_scale(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            cfg = dict(scale_run=str(path), annotations=str(path / "labels.json"), weights=str(path / "model.pt"),
                       imgsz=640, tiny_threshold=12, bin_edges=[0, 2], max_det=500, iou=0.7,
                       operating_conf=0.25, ap_conf=0.001, match_iou=0.5)
            labels = Path(cfg["annotations"])
            weights = Path(cfg["weights"])
            labels.write_text("{}", encoding="utf-8")
            weights.write_bytes(b"test fixture")
            contents = {
                "config.json": cfg,
                "manifest.json": dict(status="completed", weight_sha256=sha256(weights)),
                "scale_summary.json": dict(selected_threshold=dict(threshold_px=12)),
                "development-640-scale.json": dict(annotations_sha256=sha256(labels), split="development", imgsz=640,
                                                   metrics=dict(bins=[dict(lower_px=0), dict(lower_px=2)])),
            }
            for name, value in contents.items():
                (path / name).write_text(json.dumps(value), encoding="utf-8")
            for name in ("development-640-targets.csv", "development-640-work.jsonl", "development-640-ap.jsonl"):
                (path / name).write_text("", encoding="utf-8")
            _, hashes = frozen_inputs(cfg)
            self.assertEqual(hashes["weights"], sha256(weights))
            with self.assertRaisesRegex(ValueError, "极小阈值"):
                frozen_inputs({**cfg, "tiny_threshold": 16})
            weights.write_bytes(b"different fixture")
            with self.assertRaisesRegex(ValueError, "冻结权重"):
                frozen_inputs(cfg)
