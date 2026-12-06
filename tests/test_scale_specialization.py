"""明确检查两检测头的正负样本、权重与梯度。"""

import unittest
from functools import partial
from types import SimpleNamespace

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import E2ELoss

from map_yolo.scale_policy import effective_sides, scale_weights
from map_yolo.stage1_train import RecallConfig, RecallLoss


class ScaleSpecializationTest(unittest.TestCase):
    def test_sizes_use_current_input_and_keep_short_side(self):
        box = torch.tensor([[.5, .5, .05, .2]])
        s, short = effective_sides(box, torch.tensor([160, 320]))
        torch.testing.assert_close(short, torch.tensor([16.0]))
        torch.testing.assert_close(s, torch.tensor([512.0]).sqrt())
        s2, _ = effective_sides(box, torch.tensor([320, 640]))
        torch.testing.assert_close(s2, s * 2)

    def test_weights_are_monotone_and_use_boundary(self):
        side = torch.tensor([4.0, 8.0, 16.0])
        step = scale_weights(side, "step_weight", 8, .25, 4)
        smooth = scale_weights(side, "sigmoid_weight", 8, .25, 4)
        torch.testing.assert_close(step, torch.tensor([.25, 1.0, 1.0]))
        self.assertTrue(torch.all(smooth[1:] > smooth[:-1]))
        self.assertAlmostEqual(smooth[1].item(), .625)

    def test_dual_head_tiny_is_neutral_and_large_still_matches(self):
        torch.manual_seed(101)
        model = DetectionModel("yolo26n.yaml", nc=10, verbose=False).train()
        model.args = SimpleNamespace(box=7.5, cls=.5, dfl=1.5, epochs=3)
        pred = model(torch.rand(2, 3, 128, 128))
        batch = dict(batch_idx=torch.tensor([0, 1]), cls=torch.tensor([[0.], [4.]]),
                     bboxes=torch.tensor([[.25, .25, 2 / 128, 2 / 128], [.65, .65, .34, .34]]))
        loss = E2ELoss(model, loss_fn=partial(RecallLoss, cfg=RecallConfig(scale_mode="hard_ignore")))
        for name, criterion in (("one2many", loss.one2many), ("one2one", loss.one2one)):
            p = dict(pred[name], scores=pred[name]["scores"].detach().clone().requires_grad_())
            (fg, _, _, pts, stride), result, _ = criterion.get_assigned_targets_and_loss(p, batch)
            xy = pts * stride
            near = ((xy > 24) & (xy < 40)).all(dim=1)
            gradient = torch.autograd.grad(result[1], p["scores"])[0]
            self.assertFalse(fg[0].any())
            self.assertTrue(fg[1].any())
            self.assertTrue(near.any())
            self.assertEqual(float(gradient[0, :, near].abs().sum()), 0)
            self.assertGreater(float(gradient[0, :, ~near].abs().sum()), 0)
            self.assertTrue(torch.isfinite(result).all())
        for mode in ("uniform", "step_weight", "sigmoid_weight"):
            criterion = E2ELoss(model, loss_fn=partial(RecallLoss, cfg=RecallConfig(scale_mode=mode)))
            result, _ = criterion(pred, batch)
            self.assertTrue(torch.isfinite(result).all())
