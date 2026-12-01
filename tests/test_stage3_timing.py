"""用假请求验证速度复测的抽样、配对顺序与汇总，不占用 GPU。"""

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from time_stage3_benchmark import STAGE_TIMES, measure_split, sample_images, summary_rows, timing_schedule


def input_manifest(files):
    return dict(sources={"train": {"image_root": "images"}},
                splits={"parameters": {"files": files, "source": "train"}})


def request_result(duration, crop_count):
    return dict({key: 0.25 for key in STAGE_TIMES}, e2e_ms=duration, peak_allocated_mib=None,
                peak_reserved_mib=None, model_inputs=crop_count + 1, candidate_count=crop_count + 1,
                union_ratio=0.01 * crop_count, crop_boxes=[(0, 0, 3, 3)] * crop_count, detections=[])


class StageThreeTimingTests(unittest.TestCase):
    def test_sampling_is_reproducible_when_manifest_list_order_changes(self):
        files = [f"{i}.jpg" for i in range(20)]
        first = sample_images(input_manifest(files), "parameters", 12, 42)
        second = sample_images(input_manifest(files[::-1]), "parameters", 12, 42)
        self.assertEqual(first, second)
        self.assertEqual(len(set(first)), 12)
        self.assertTrue(all(path.parent == Path("images") for path in first))

    def test_schedule_pairs_every_supported_budget_and_reverses_method_blocks(self):
        images = [Path(file) for file in ("1.jpg", "2.jpg")]
        methods = ["A", "B", "C", "D7", "D19", "D42", "E", "F", "G", "EN"]
        budgets = [1, 2, 4, 8, 12, 16, 32]
        first = list(timing_schedule(images, methods, budgets, 0, 42))
        second = list(timing_schedule(images, methods, budgets, 1, 42))
        self.assertEqual([method for method, _ in first], [method for method, _ in reversed(second)])
        for method, requests in first:
            choices = [0] if method in ("A", "B") else [24] if method == "EN" else budgets
            self.assertCountEqual(requests, [(image, budget) for image in images for budget in choices])

    def test_summary_distinguishes_numbers_of_requests_and_images(self):
        rows = [
            {**request_result(ms, crops), "method": "G", "budget": 4, "image": file, "crop_count": crops}
            for ms, crops, file in ((10, 3, "1.jpg"), (20, 2, "2.jpg"), (30, 3, "1.jpg"), (40, 4, "2.jpg"))
        ]
        result, = summary_rows(rows)
        self.assertEqual(result["num_requests"], 4)
        self.assertEqual(result["num_images"], 2)
        self.assertEqual(result["median_e2e_ms"], 25)
        self.assertEqual(result["p90_e2e_ms"], 37)
        self.assertEqual(result["mean_crops"], 3)
        self.assertEqual(result["mean_stage_ms"]["background_ms"], 0.25)
        self.assertIsNone(result["peak_allocated_mib"])

    def test_warmups_are_not_recorded_and_existing_measurement_is_preserved(self):
        manifest = input_manifest(["frame1.jpg", "frame2.jpg"])
        cfg = dict(timing=dict(seed=42, warmup=1, repeats=2, images_per_split=2),
                   methods=["A", "G"], budgets=[1, 2], device="cpu", operating_conf=0.25)
        counts = dict(predictors=0, requests=0)

        def predictor(method, actual_cfg, confidence):
            counts["predictors"] += 1
            self.assertIs(actual_cfg, cfg)
            self.assertEqual(confidence, 0.25)
            return method

        def request(image, method, budget, model, actual_cfg, profile):
            counts["requests"] += 1
            self.assertEqual(method, model)
            return request_result(10.0 + budget, budget)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            summaries = measure_split(root, manifest, {}, cfg, "parameters", predictor, request)
            self.assertEqual(counts, dict(predictors=4, requests=16))
            self.assertEqual(sum(summary["num_requests"] for summary in summaries), 12)
            state = json.loads((root / "parameters" / "timing_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(state["status"], "completed")
            raw = (root / "parameters" / "timing.jsonl").read_text(encoding="utf-8")
            self.assertEqual([json.loads(line)["order"] for line in raw.splitlines()], list(range(1, 13)))
            with self.assertRaises(FileExistsError):
                measure_split(root, manifest, {}, cfg, "parameters", predictor, request)
            self.assertEqual((root / "parameters" / "timing.jsonl").read_text(encoding="utf-8"), raw)
