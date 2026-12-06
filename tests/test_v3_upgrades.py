"""CPU-fast unit tests for v3 journal upgrades (external mechanisms + CTCF-CalibNet)."""

from __future__ import annotations

import unittest
import numpy as np

from map_yolo.ctcf_calibnet import CTCFCalibNet, extract_crop_features, fuse_ctcf_calibnet, train_calibnet
from map_yolo.external_mechanisms import fuse_ibs_nms, select_box_cluster_windows, select_density_cc_windows


class ExternalMechanismTests(unittest.TestCase):
    def test_box_cluster_and_density_cc_selectors(self):
        scout = [
            {"class_id": 1, "confidence": 0.4, "xyxy": [100, 100, 110, 110]},
            {"class_id": 1, "confidence": 0.3, "xyxy": [115, 105, 125, 115]},
            {"class_id": 1, "confidence": 0.5, "xyxy": [800, 500, 820, 520]},
        ]
        w_clus = select_box_cluster_windows(scout, (765, 1360), limit=4, side=320)
        w_dens = select_density_cc_windows(scout, (765, 1360), limit=4, side=320)
        self.assertGreaterEqual(len(w_clus), 2)
        self.assertGreaterEqual(len(w_dens), 2)

    def test_ibs_nms_drops_internal_border_truncation_keeps_outer_edge(self):
        base = [{"class_id": 1, "confidence": 0.6, "xyxy": [500, 500, 520, 520]}]
        win = (100, 0, 420, 320)  # Top=0 is outer image boundary; Left=100 is internal cut edge
        local = [[
            {"class_id": 1, "confidence": 0.9, "xyxy": [102, 50, 120, 70]},   # 2px from internal left edge -> DROP
            {"class_id": 1, "confidence": 0.8, "xyxy": [200, 2, 220, 22]},    # 2px from outer top edge -> KEEP
        ]]
        out = fuse_ibs_nms(base, local, [win], (765, 1360), border_px=8.0)
        confs = [round(r["confidence"], 2) for r in out]
        self.assertEqual(confs, [0.8, 0.6])


class CalibNetTests(unittest.TestCase):
    def test_calibnet_trains_and_preserves_protected_scout(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(200, 6)).astype(np.float32)
        y = (x[:, 0] + 0.5 * x[:, 2] - x[:, 3] > 0).astype(np.float32)
        model, stats = train_calibnet(x, y, epochs=30, seed=42)
        self.assertEqual(stats["params"], 129)
        self.assertLess(stats["final_loss"], 1.5)

        base = [{"class_id": 1, "confidence": 0.65, "xyxy": [200.0, 200.0, 220.0, 220.0]}]
        local = [[{"class_id": 1, "confidence": 0.70, "xyxy": [201.0, 201.0, 221.0, 221.0]}]]
        out = fuse_ctcf_calibnet(base, local, [(100, 100, 420, 420)], (765, 1360), budget=1, model=model)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["xyxy"], [200.0, 200.0, 220.0, 220.0])
        self.assertAlmostEqual(out[0]["confidence"], 0.65)


if __name__ == "__main__":
    unittest.main()
