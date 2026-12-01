"""离线验证原始文件检查、极小目标边界、恢复和候选覆盖。"""

import gzip
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_stage3_benchmark import candidate_summary, pair_files, read_predictions, recovery, score_predictions
from evaluate_stage3_matched_windows import eligible_names


class BenchmarkEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.image = dict(id=8, file_name="frame.jpg", width=1280, height=640)
        self.truth = dict(
            images=[self.image],
            categories=[dict(id=1, name="target")],
            annotations=[
                dict(id=5, image_id=8, category_id=1, bbox=[10, 10, 20, 20], iscrowd=0),
                dict(id=6, image_id=8, category_id=1, bbox=[100, 100, 24, 24], iscrowd=0),
            ],
        )

    def test_area_boundary_and_global_recovery(self):
        small = dict(xyxy=[10, 10, 30, 30], confidence=0.7, class_id=1)
        boundary = dict(xyxy=[100, 100, 124, 124], confidence=0.8, class_id=1)
        cfg = dict(imgsz=640, tiny_px=12, match_iou=0.5, max_det=500)
        baseline, tiny_ids = score_predictions(self.truth, {8: [boundary]}, {8: [boundary]}, cfg, "pycocotools")
        improved, _ = score_predictions(self.truth, {8: [small, boundary]}, {8: [small, boundary]}, cfg,
                                        "pycocotools")
        self.assertEqual(tiny_ids, {5})
        self.assertEqual(baseline["tiny"]["ground_truth_count"], 1)
        self.assertEqual(baseline["tiny"]["ap50"], 0)
        self.assertAlmostEqual(improved["tiny"]["ap50"], 1)
        self.assertEqual(recovery(improved, baseline)["tiny"]["recovered"], 1)
        self.assertEqual(recovery(improved, baseline)["overall"]["lost"], 0)

    def test_candidate_coverage_requires_one_window(self):
        traces = {8: dict(crop_boxes=[[10, 10, 18, 30], [22, 10, 30, 30]],
                          model_inputs=3, candidate_count=2)}
        result = candidate_summary(self.truth, traces, {5}, 0.5)
        self.assertEqual(result["tiny_recall"], 0)
        self.assertEqual(result["mean_windows"], 2)
        self.assertAlmostEqual(result["mean_crop_area_ratio"], 320 / (1280 * 640))

    def test_raw_predictions_check_geometry_and_dimensions(self):
        row = dict(image="frame.jpg", width=1280, height=640, crop_boxes=[], candidate_count=0,
                   model_inputs=1, detections=[dict(xyxy=[5, 5, 5, 9], class_id=0, confidence=0.5)])
        with TemporaryDirectory() as directory:
            path = Path(directory) / "A-0-work.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            predictions, _, invalid = read_predictions(path, [self.image], conf=0.25, max_det=500, budget=0)
            self.assertEqual(predictions, {8: []})
            self.assertEqual(invalid, 1)
            row["width"] = 1279
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                stream.write(json.dumps(row) + "\n")
            with self.assertRaises(ValueError):
                read_predictions(path, [self.image], conf=0.25, max_det=500, budget=0)

    def test_paired_files_ignore_partial_and_ap_only_entries(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)
            for name in ("A-0-ap.jsonl.gz", "A-0-work.jsonl.gz", "G-4-ap.jsonl.gz", "G-4-work.jsonl.gz.partial"):
                (path / name).touch()
            self.assertEqual(set(pair_files(path)), {("A", 0)})
            with self.assertRaises(ValueError):
                pair_files(path, [("A", 0), ("G", 4)])

    def test_exact_window_audit_uses_distinct_windows_with_required_side(self):
        crops = [[0, 0, 320, 320], [20, 20, 340, 340]]
        frames = [
            dict(image="valid.jpg", crop_boxes=crops, model_inputs=3),
            dict(image="repeated.jpg", crop_boxes=crops[:1] * 2, model_inputs=3),
            dict(image="short.jpg", crop_boxes=[crops[0], [20, 20, 340, 339]], model_inputs=3),
            dict(image="incomplete.jpg", crop_boxes=crops[:1], model_inputs=2),
        ]
        with TemporaryDirectory() as directory:
            path = Path(directory) / "G-2-work.jsonl.gz"
            with gzip.open(path, "wt", encoding="utf-8") as stream:
                for row in frames:
                    stream.write(json.dumps(row) + "\n")
            accepted, all_names = eligible_names(path, 2, 320)
            self.assertEqual(accepted, {"valid.jpg"})
            self.assertEqual(all_names, {row["image"] for row in frames})


if __name__ == "__main__":
    unittest.main()
