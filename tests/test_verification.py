"""检查新旧记录的校验入口对合法结果和人为篡改的结果作出不同判断。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import sha256
from test import verify


class VerificationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        (self.folder / "full").mkdir()
        Image.new("RGB", (16, 12)).save(self.folder / "full/000.png")
        self.write("config.json", dict(images=["test.png"], modes=["full"], device="cpu", repeats=1))
        self.write("manifest.json", dict(status="completed", schema_version=2,
                                         sha256_config=sha256(self.folder / "config.json")))
        self.row = dict(image="test.png", image_index=0, repeat=1, mode="full", width=16, height=12,
                        device="cpu", e2e_ms=4.0, inference_ms=2.5, model_inputs=1, model_batches=1,
                        slice_count=0, standard_passes=1, detections=[],
                        peak_allocated_mib=None, peak_reserved_mib=None)
        self.summary = dict(image="test.png", mode="full", repeats=1, detection_counts=[0],
                            min_ms=4.0, max_ms=4.0, median_ms=4.0, mean_ms=4.0,
                            mean_inference_ms=2.5, slice_count=0, standard_passes=1,
                            max_peak_allocated_mib=None, max_peak_reserved_mib=None)
        self.write("full/predictions.jsonl", self.row)
        self.write("full/summary.json", [self.summary])

    def write(self, name, value):
        (self.folder / name).write_text(json.dumps(value), encoding="utf-8")

    def test_verifies_outputs_and_rejects_wrong_summary(self):
        verify(self.folder)
        self.summary["mean_ms"] = 9.0
        self.write("full/summary.json", [self.summary])
        with self.assertRaisesRegex(ValueError, "mean_ms"):
            verify(self.folder)

    def test_rejects_impossible_stage_time(self):
        self.row["inference_ms"] = 8.0
        self.write("full/predictions.jsonl", self.row)
        with self.assertRaisesRegex(ValueError, "分段耗时"):
            verify(self.folder)
