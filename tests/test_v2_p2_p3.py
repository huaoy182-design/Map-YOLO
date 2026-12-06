"""CPU-only unit tests for Map-YOLO v2 Priority 2 (CTCF-Refine v2) and Priority 3 (Dynamic Budget)."""

from __future__ import annotations

import unittest
import numpy as np

from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.ctcf_refine_v2 import SoftRefineConfig, fuse_ctcf_refine_v2
from map_yolo.dynamic_budget import (
    DynamicBudgetPolicy,
    calibrate_dynamic_policy,
    canvas_utilities,
    unnormalized_p3_marginal_gains,
)


class SoftRefineV2Tests(unittest.TestCase):
    def test_interior_gate_blocks_cut_border_and_blends_interior(self):
        base = [{"class_id": 1, "confidence": 0.60, "xyxy": [100.0, 100.0, 120.0, 120.0]}]
        window = (98, 98, 418, 418)  # Left/top internal border is 2 px away from Scout box
        crop_near_border = [{"class_id": 1, "confidence": 0.80, "xyxy": [101.0, 101.0, 121.0, 121.0]}]
        cfg = FusionConfig(tau_by_budget={1: 0.2}, temperature=1.0, eta=1.0, taper_px=0.0)

        # Near-border crop is blocked when min_cut_px = 12.0
        out_blocked = fuse_ctcf_refine_v2(
            base, [crop_near_border], [window], (600, 800), budget=1, config=cfg,
            soft_cfg=SoftRefineConfig(alpha=0.5, refine_iou=0.7, refine_conf_margin=0.0, min_cut_px=12.0),
        )
        self.assertEqual(out_blocked[0]["xyxy"], [100.0, 100.0, 120.0, 120.0])
        self.assertAlmostEqual(out_blocked[0]["confidence"], 0.60)

        # Interior window allows 50/50 soft convex blend
        interior_window = (50, 50, 370, 370)
        out_blended = fuse_ctcf_refine_v2(
            base, [crop_near_border], [interior_window], (600, 800), budget=1, config=cfg,
            soft_cfg=SoftRefineConfig(alpha=0.5, refine_iou=0.7, refine_conf_margin=0.0, min_cut_px=12.0),
        )
        self.assertEqual(out_blended[0]["xyxy"], [100.5, 100.5, 120.5, 120.5])
        self.assertAlmostEqual(out_blended[0]["confidence"], 0.60)

    def test_alpha_zero_matches_ctcf_exactly(self):
        base = [{"class_id": 1, "confidence": 0.55, "xyxy": [100.0, 100.0, 120.0, 120.0]}]
        crops = [[{"class_id": 1, "confidence": 0.85, "xyxy": [101.0, 101.0, 121.0, 121.0]}]]
        windows = [(50, 50, 370, 370)]
        cfg = FusionConfig(tau_by_budget={1: 0.2}, temperature=1.0, eta=1.0)
        ref = fuse_ctcf(base, crops, windows, (600, 800), budget=1, config=cfg)
        out = fuse_ctcf_refine_v2(base, crops, windows, (600, 800), budget=1, config=cfg,
                                  soft_cfg=SoftRefineConfig(alpha=0.0))
        self.assertEqual(out, ref)


class DynamicBudgetTests(unittest.TestCase):
    def test_unnormalized_gains_distinguish_empty_vs_crowded_scene(self):
        empty_p3 = np.full((32, 64), 0.0001, dtype=np.float32)
        crowded_p3 = np.full((32, 64), 0.25, dtype=np.float32)
        windows = [(0, 0, 320, 320), (320, 0, 640, 320), (0, 320, 320, 640), (320, 320, 640, 640)]
        g_empty = unnormalized_p3_marginal_gains(empty_p3, windows, (640, 1280))
        g_crowd = unnormalized_p3_marginal_gains(crowded_p3, windows, (640, 1280))
        self.assertGreater(sum(g_crowd), 20.0 * sum(g_empty))
        g1, g2 = canvas_utilities(g_crowd)
        self.assertGreater(g1, 0.0)
        self.assertEqual(g2, 0.0)

    def test_calibration_shifts_budget_with_lambda(self):
        records = [
            dict(g1=0.01, g2=0.001, tp0=0, tp4=0, tp8=0, gt_tiny=1),
            dict(g1=0.10, g2=0.005, tp0=1, tp4=5, tp8=5, gt_tiny=6),
            dict(g1=0.25, g2=0.150, tp0=2, tp4=8, tp8=15, gt_tiny=18),
        ]
        pol_low, stat_low = calibrate_dynamic_policy(records, lam=0.01)
        pol_high, stat_high = calibrate_dynamic_policy(records, lam=0.40)
        self.assertIsInstance(pol_low, DynamicBudgetPolicy)
        self.assertGreaterEqual(stat_low["mean_k"], stat_high["mean_k"])
        self.assertEqual(pol_low.decide(0.01, 0.001), 0)
        self.assertEqual(pol_low.decide(0.25, 0.150), 8)


if __name__ == "__main__":
    unittest.main()
