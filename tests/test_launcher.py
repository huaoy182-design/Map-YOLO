"""模拟子进程成功或失败，验证实验清单、输入指纹和日志保留行为。"""

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_experiment import ROOT, launch


class LauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        cfg = json.loads((ROOT / "configs/baseline.json").read_text(encoding="utf-8"))
        asset = self.folder / "asset"
        asset.write_bytes(b"unit-test")
        self.output = self.folder / "runs"
        cfg.update(weights=str(asset), images=[str(asset)], output_root=str(self.output))
        self.config = self.folder / "test.json"
        self.config.write_text(json.dumps(cfg), encoding="utf-8")

    @patch("subprocess.run")
    def test_completed_run_records_code_inputs_and_order(self, execute):
        output = launch(self.config)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "completed")
        self.assertIn(hashlib.sha256(b"unit-test").hexdigest(), manifest["sha256_inputs"].values())
        self.assertIn("src/map_yolo/detectors.py", manifest["sha256_code"])
        modes = [call.args[0][-2] for call in execute.call_args_list if "map_yolo.experiment" in call.args[0]]
        self.assertEqual(modes, ["full", "sahi"])

    @patch("subprocess.run", side_effect=subprocess.CalledProcessError(1, "probe"))
    def test_failed_probe_keeps_diagnostics(self, _execute):
        with self.assertRaises(subprocess.CalledProcessError):
            launch(self.config)
        output, = self.output.iterdir()
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["status"], "failed")
        self.assertTrue((output / "config.json").is_file())
        self.assertTrue((output / "run.log").is_file())
