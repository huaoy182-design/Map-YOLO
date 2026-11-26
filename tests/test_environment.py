"""验证环境采集、算子检查与失败报告。"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from map_yolo import environment


class EnvironmentTests(unittest.TestCase):
    def test_report_is_serializable_and_records_torch(self):
        report = json.loads(json.dumps(environment.collect_environment()))
        self.assertEqual(report["packages"]["torch"], torch.__version__)
        self.assertEqual(report["cuda_available"], torch.cuda.is_available())

    def test_operators_on_cpu(self):
        self.assertTrue(environment.check_operators("cpu")["passed"])

    @unittest.skipUnless(torch.cuda.is_available(), "没有可用 CUDA")
    def test_operators_on_cuda(self):
        self.assertTrue(environment.check_operators("cuda:0")["passed"])

    def test_failed_probe_writes_diagnostic(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "probe.json")
            with patch.object(environment, "collect_environment", return_value={}), \
                 patch.object(environment, "check_operators", side_effect=RuntimeError("driver")), \
                 patch("builtins.print"):
                status = environment.main(["--device", "cuda:0", "--output", str(path)])
            self.assertEqual(status, 1)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["operator_check"]["error"], "driver")
