"""CPU-fast unit tests for Map-YOLO v2 Priority 1 (YOLO26n-P234 + NWD-TAL)."""

from __future__ import annotations

from pathlib import Path
import unittest
import torch
from ultralytics.nn.tasks import DetectionModel

from map_yolo.sniper_v2_p2 import (
    NWDAwareTaskAlignedAssigner,
    SniperV2Config,
    SniperV2Loss,
    transfer_t0_backbone_weights,
)

ROOT = Path(__file__).resolve().parents[1]
P234_YAML = ROOT / "configs/v2_research/yolo26n_p234.yaml"
T0_INIT = ROOT / "runs/stage4/training/T0_640/weights/last.pt"


class SniperV2P2Tests(unittest.TestCase):
    def test_p234_yaml_builds_strides_4_8_16_and_transfers_t0_backbone(self):
        model = DetectionModel(str(P234_YAML), ch=3, nc=10, verbose=False)
        strides = [int(s) for s in model.stride.tolist()]
        self.assertEqual(strides, [4, 8, 16])
        params = sum(p.numel() for p in model.parameters())
        # Dropping P5 head keeps P2-P3-P4 compact (< 2.5M params)
        self.assertLess(params, 2_500_000)

        if T0_INIT.is_file():
            stats = transfer_t0_backbone_weights(model, T0_INIT)
            self.assertGreater(stats["transferred_tensors"], 150)

        model.eval()
        with torch.no_grad():
            out416 = model(torch.zeros(1, 3, 416, 416))
            out960 = model(torch.zeros(1, 3, 960, 960))
        self.assertIsNotNone(out416)
        self.assertIsNotNone(out960)

    def test_nwd_tal_assigner_gives_positive_overlap_for_disjoint_tiny_boxes(self):
        gt = torch.tensor([[10.0, 10.0, 16.0, 16.0]])     # 6x6 tiny target
        pd = torch.tensor([[18.0, 10.0, 24.0, 16.0]])     # 2px gap -> IoU = 0
        vanilla = NWDAwareTaskAlignedAssigner(topk=10, num_classes=10, tal_nwd_weight=0.0)
        nwd_tal = NWDAwareTaskAlignedAssigner(topk=10, num_classes=10, tal_nwd_weight=0.5, nwd_constant=12.8,
                                             decouple_tal_quality=False)
        self.assertAlmostEqual(float(vanilla.iou_calculation(gt, pd).item()), 0.0, places=6)
        self.assertGreater(float(nwd_tal.iou_calculation(gt, pd).item()), 0.20)

    def test_decoupled_tal_ranks_disjoint_tiny_box_without_inflating_quality(self):
        assigner = NWDAwareTaskAlignedAssigner(topk=1, num_classes=1, decouple_tal_quality=True)
        gt = torch.tensor([[[10.0, 10.0, 12.0, 12.0]]])
        pred = gt + torch.tensor([2.0, 0.0, 2.0, 0.0])  # 2 px horizontal shift, zero IoU
        scores = torch.tensor([[[0.8]]])
        labels = torch.zeros((1, 1, 1))
        valid = torch.ones((1, 1, 1), dtype=torch.bool)

        alignment, overlaps = assigner.get_box_metrics(scores, pred, labels, gt, valid)
        self.assertGreater(alignment.item(), 0.0)
        self.assertEqual(overlaps.item(), 0.0)
        _, _, target_scores, foreground, _ = assigner(
            scores, pred, torch.tensor([[11.0, 11.0]]), labels, gt, valid
        )
        self.assertTrue(foreground.item())
        self.assertEqual(target_scores.item(), 0.0)

    def test_sniper_v2_loss_forward_backward_on_p234_with_ignore_class(self):
        from ultralytics.utils import DEFAULT_CFG
        model = DetectionModel(str(P234_YAML), ch=3, nc=10, verbose=False)
        model.args = DEFAULT_CFG
        model.train()
        cfg = SniperV2Config(nwd_weight=0.5, tal_nwd_weight=0.5)
        loss_fn = SniperV2Loss(model, tal_topk=7, tal_topk2=1, cfg=cfg)
        self.assertTrue(loss_fn.assigner.decouple_tal_quality)
        self.assertEqual(loss_fn.assigner.stride, [4, 8, 16])
        self.assertEqual(loss_fn.assigner.topk2, 1)
        x = torch.randn(1, 3, 128, 128)
        preds = model(x)
        # E2E Detect returns dict {"one2many": ..., "one2one": ...}
        o2m = preds["one2many"] if isinstance(preds, dict) else preds
        batch = {
            "batch_idx": torch.tensor([0.0, 0.0]),
            "cls": torch.tensor([[1.0], [10.0]]),  # 1 positive + 1 ignore
            "bboxes": torch.tensor([[0.5, 0.5, 0.06, 0.06], [0.2, 0.2, 0.08, 0.08]]),
        }
        loss, _ = loss_fn(o2m, batch)
        total = loss.sum()
        self.assertTrue(torch.isfinite(total))
        total.backward()


if __name__ == "__main__":
    unittest.main()
