"""检查对照图对缺失随机种子、部分测速和完整测速的处理。"""

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plot_stage3_benchmark import read_timing, stats
from run_experiment import sha256


class PlotBenchmarkTests(unittest.TestCase):
    def test_random_seed_mean_and_range_require_three_members(self):
        rows = {(method, 8): {"measure": val} for method, val in
                (("D7", 0.10), ("D19", 0.12), ("D42", 0.05))}
        self.assertEqual(stats(rows, "D", 8, "measure"), (0.09, 0.05, 0.12))
        del rows["D19", 8]
        self.assertTrue(all(math.isnan(v) for v in stats(rows, "D", 8, "measure")))

    def test_timing_manifest_keeps_partial_or_modified_records_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "parameters"
            folder.mkdir()
            config = root / "config.json"
            config.write_text("{}\n", encoding="utf-8")
            raw = folder / "timing.jsonl"
            raw.write_text("{}\n", encoding="utf-8")
            summary = folder / "timing_summary.json"
            summary.write_text(
                json.dumps([{"method": "A", "budget": 0, "num_requests": 1}]), encoding="utf-8"
            )
            manifest = folder / "timing_manifest.json"
            manifest.write_text('{"status":"running"}', encoding="utf-8")
            self.assertEqual(read_timing(root, "parameters"), (None, {}))
            manifest.write_text(json.dumps({
                "status": "completed", "num_requests": 1, "raw_sha256": sha256(raw),
                "config_sha256": sha256(config),
            }), encoding="utf-8")
            self.assertEqual(read_timing(root, "parameters")[0], summary)
            raw.write_text('{"changed":true}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                read_timing(root, "parameters")
