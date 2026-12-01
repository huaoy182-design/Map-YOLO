"""验证消融因子隔离和每个真值窗口覆盖的计算。"""

import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_residual_ablation import coverage_fractions, profiles


class ResidualAblationTests(unittest.TestCase):
    def test_partial_windows_are_not_added_together(self):
        target = [[0, 0, 10, 10]]
        crops = [[0, 0, 4, 10], [6, 0, 10, 10]]
        np.testing.assert_allclose(coverage_fractions(target, crops), [[0.4, 0.4]])
        self.assertEqual(coverage_fractions(target, []).shape, (1, 0))

    def test_profiles_change_one_factor_relative_to_named_parent(self):
        data = json.loads((ROOT / "configs/stage3_ablation.json").read_text("utf-8"))
        variants = profiles(data)
        self.assertEqual(variants["gaussian_multiscale"]["response"]["background"], "gaussian")
        self.assertEqual(variants["mean_fusion"]["response"]["kernels"], [7, 15, 31])
        self.assertEqual(variants["window_nms"]["regions"]["crop_iou"], 0.6)
        data["profiles"][1]["response"]["fusion"] = "mean"
        with self.assertRaises(ValueError):
            profiles(data)
