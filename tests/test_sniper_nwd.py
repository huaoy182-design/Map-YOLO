"""CPU regression checks for Sniper loss, ignore geometry and crop provenance."""

import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from ultralytics.utils.instance import Instances
from ultralytics.utils.metrics import bbox_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import prepare_sniper_crops as crops
from map_yolo.sniper_nwd import SniperConfig, SniperLoss, _SniperPerspective, nwd_similarity
from map_yolo.stage1_train import IGNORE_CLASS, RecallConfig, RecallLoss


def _model(reg_max=1):
    model = torch.nn.Linear(1, 1)
    model.model = [SimpleNamespace(stride=torch.tensor([8.0]), nc=10, reg_max=reg_max)]
    model.args = SimpleNamespace(box=1.0, cls=1.0, dfl=1.0)
    return model


def _assigned_loss(cfg, *, loss_type=RecallLoss, feature_shape=(2, 4), box_side=4.0, ignore_only=False):
    """Run the real loss with four foreground assignments independent of TAL geometry."""
    height, width = feature_shape
    count = height * width
    logits = torch.zeros((1, 10, count), requires_grad=True)
    preds = dict(scores=logits, boxes=torch.ones((1, 4, count)), feats=[torch.zeros(1, 1, height, width)])
    cls = IGNORE_CLASS if ignore_only else 0
    batch = dict(cls=torch.tensor([[float(cls)]]), batch_idx=torch.tensor([0.0]),
                 bboxes=torch.tensor([[4 / (width * 8), 4 / (height * 8),
                                       box_side / (width * 8), box_side / (height * 8)]]))

    def assign(pred_scores, pred_boxes, _anchor_points, _gt_labels, gt_boxes, _mask):
        fg = torch.zeros((1, count), dtype=torch.bool)
        scores = torch.zeros_like(pred_scores)
        target_boxes = torch.zeros_like(pred_boxes)
        if gt_boxes.shape[1]:
            fg[0, :4] = True
            scores[0, :4, 0] = 1.0
            target_boxes[0, :4] = gt_boxes[0, 0]
        return None, target_boxes, scores, fg, torch.zeros((1, count), dtype=torch.long)

    criterion = loss_type(_model(), cfg=cfg)
    criterion.assigner = assign
    _, losses, _ = criterion.get_assigned_targets_and_loss(preds, batch)
    grad, = torch.autograd.grad(losses[1], logits)
    return losses.detach(), grad


class NwdTest(unittest.TestCase):
    def test_identity_symmetry_and_gaussian_size_term(self):
        pred = torch.tensor([[0., 0., 4., 4.], [5., 10., 1., 3.]], dtype=torch.float64, requires_grad=True)
        gt = torch.tensor([[1., 2., 9., 4.], [0., 0., 4., 4.]], dtype=torch.float64)
        identity = nwd_similarity(pred, pred.detach())
        torch.testing.assert_close(identity, torch.ones_like(identity), rtol=0, atol=0)
        grad, = torch.autograd.grad(identity.sum(), pred)
        torch.testing.assert_close(grad, torch.zeros_like(grad), rtol=0, atol=0)
        actual = nwd_similarity(pred, gt)
        torch.testing.assert_close(actual, nwd_similarity(gt, pred), rtol=0, atol=0)
        expected = math.exp(-math.sqrt(15 + 1e-7) / 12.8)
        self.assertAlmostEqual(actual[0].item(), expected, places=13)
        self.assertTrue(torch.all((actual > 0) & (actual < 1)).item())
        invalid = torch.tensor([2., 3., 0., 1.])
        degenerate = torch.tensor([1., 2., 1., 2.])
        self.assertEqual(nwd_similarity(invalid, degenerate).item(), 1.0)

    def test_disjoint_tiny_boxes_have_useful_gradient(self):
        pred = torch.tensor([0., 0., 4., 4.], requires_grad=True)
        target = torch.tensor([9., 0., 13., 4.])
        self.assertEqual(bbox_iou(pred, target, xywh=False).item(), 0.0)
        grad, = torch.autograd.grad(1 - nwd_similarity(pred, target), pred)
        self.assertTrue(torch.isfinite(grad).all().item())
        self.assertLess(grad[0].item(), 0)
        self.assertLess(grad[2].item(), 0)

    def test_scale_and_constant(self):
        a = torch.tensor([0., 0., 4., 4.], dtype=torch.float64)
        b = torch.tensor([3., 4., 7., 8.], dtype=torch.float64)
        value = nwd_similarity(a, b)
        torch.testing.assert_close(value, nwd_similarity(2 * a, 2 * b, constant=25.6, eps=4e-7))
        self.assertAlmostEqual(value.item(), nwd_similarity(2 * a, 2 * b, constant=25.6).item(), places=5)
        self.assertLess(nwd_similarity(2 * a, 2 * b).item(), value.item())
        self.assertGreater(nwd_similarity(a, b, constant=25.6).item(), value.item())

    def test_half_precision_pixels_are_promoted_before_squaring(self):
        pred = torch.tensor([[0, 0, 4, 4]], dtype=torch.float16, requires_grad=True)
        target = torch.tensor([[300, 10, 304, 14]], dtype=torch.float16)
        value = nwd_similarity(pred, target, constant=100)
        self.assertGreater(value.item(), 0)
        self.assertEqual(value.dtype, torch.float32)
        self.assertTrue(torch.isfinite(torch.autograd.grad(value.sum(), pred)[0]).all().item())

    def test_selective_hybrid_uses_pixels_and_preserves_dfl(self):
        pred = torch.tensor([[[0., 0., 0.5, 0.5], [0., 0., 2.5, 2.5]]])
        target = pred + 0.75
        stride = torch.tensor([[8.], [16.]])
        fg = torch.tensor([[True, True]])
        scores = torch.tensor([[[0.5], [0.8]]])
        denom = scores.sum()
        ciou = bbox_iou(pred, target, xywh=False, CIoU=True).squeeze()
        nwd = nwd_similarity(pred * stride, target * stride).squeeze()
        for reg_max in (1, 4):
            inputs = (torch.ones(1, 2, 4 * reg_max), pred, torch.tensor([[0.5, 0.5], [1.5, 1.5]]), target,
                      scores, denom, fg, torch.tensor([416., 416.]), stride)
            ciou_loss = SniperLoss(_model(reg_max), cfg=SniperConfig(nwd_weight=0)).bbox_loss
            base_box, base_dfl = ciou_loss(*inputs)
            for cutoff, fraction in ((32.0, torch.tensor([0.5, 0.])), (None, torch.tensor([0.5, 0.5])),
                                     (1.0, torch.tensor([0., 0.]))):
                with self.subTest(cutoff=cutoff, reg_max=reg_max):
                    criterion = SniperLoss(_model(reg_max), cfg=SniperConfig(nwd_max_px=cutoff))
                    box, dfl = criterion.bbox_loss(*inputs)
                    mixed = (1 - ciou) * (1 - fraction) + (1 - nwd) * fraction
                    torch.testing.assert_close(box, (mixed * scores.flatten()).sum() / denom)
                    torch.testing.assert_close(dfl, base_dfl, rtol=0, atol=0)
                    if cutoff == 1.0:
                        torch.testing.assert_close(box, base_box, rtol=0, atol=0)


class DenominatorTest(unittest.TestCase):
    def test_uniform_weights_keep_loss_and_gradient(self):
        for mode in (None, "step_weight", "sigmoid_weight"):
            with self.subTest(mode=mode):
                cfg = dict(scale_mode=mode, scale_small_weight=1.0)
                old, old_grads = _assigned_loss(RecallConfig(**cfg))
                new, new_grads = _assigned_loss(RecallConfig(**cfg, decouple_neg_denom=True))
                torch.testing.assert_close(new, old, rtol=1e-6, atol=1e-7)
                torch.testing.assert_close(new_grads, old_grads, rtol=0, atol=0)

    def test_step_weights_do_not_amplify_background_gradient(self):
        _, uniform = _assigned_loss(RecallConfig())
        _, coupled = _assigned_loss(RecallConfig(scale_mode="step_weight", scale_small_weight=0.25))
        _, decoupled = _assigned_loss(RecallConfig(scale_mode="step_weight", scale_small_weight=0.25,
                                                  decouple_neg_denom=True))
        torch.testing.assert_close(coupled[..., 4:], 4 * uniform[..., 4:], rtol=0, atol=0)
        torch.testing.assert_close(decoupled[..., 4:], uniform[..., 4:], rtol=0, atol=0)
        torch.testing.assert_close(decoupled[..., :4], coupled[..., :4], rtol=0, atol=0)

    def test_stride_relative_threshold_references_actual_input_long_side(self):
        cfg = RecallConfig(scale_mode="step_weight", stride_relative=True, scale_threshold=12.)
        _, at_240 = _assigned_loss(cfg, feature_shape=(10, 30), box_side=10.)
        _, at_480 = _assigned_loss(cfg, feature_shape=(10, 60), box_side=10.)
        self.assertEqual(at_240[0, 0, 4].item(), 0.125)
        self.assertEqual(at_480[0, 0, 4].item(), 0.5)

    def test_zero_nwd_weight_matches_recall_loss_with_same_flags(self):
        expected, grad = _assigned_loss(RecallConfig(use_ignore_regions=True, decouple_neg_denom=True))
        actual, sniper_grad = _assigned_loss(SniperConfig(nwd_weight=0), loss_type=SniperLoss)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(sniper_grad, grad, rtol=0, atol=0)

    def test_ignore_only_batch_masks_background_gradient_and_has_no_box_loss(self):
        loss, grad = _assigned_loss(SniperConfig(), loss_type=SniperLoss, ignore_only=True)
        torch.testing.assert_close(grad[..., 0], torch.zeros_like(grad[..., 0]), rtol=0, atol=0)
        torch.testing.assert_close(grad[..., 1:], torch.full_like(grad[..., 1:], 0.5), rtol=0, atol=0)
        self.assertEqual(loss[0].item(), 0.0)
        self.assertEqual(loss[2].item(), 0.0)


class CropTest(unittest.TestCase):
    def test_clip_half_inclusive_and_drop_fragments_to_ignore(self):
        window = (100, 200, 420, 520)
        exactly_half = crops.ObjectBox((90, 210, 20, 10), 3, 200)
        fragment = crops.ObjectBox((89, 210, 20, 10), 3, 200)
        one_pixel = crops.ObjectBox((99, 245, 2, 10), 5, 20)
        official_ignore = crops.ObjectBox((110, 210, 12, 32), IGNORE_CLASS, 384)
        self.assertEqual(crops.crop_label(exactly_half, window), (3, (0, 10, 10, 10)))
        self.assertEqual(crops.crop_label(fragment, window), (IGNORE_CLASS, (0, 10, 9, 10)))
        self.assertEqual(crops.crop_label(one_pixel, window), (IGNORE_CLASS, (0, 45, 1, 10)))
        self.assertEqual(crops.crop_label(official_ignore, window), (IGNORE_CLASS, (10, 10, 12, 32)))
        self.assertIsNone(crops.crop_label(crops.ObjectBox((90, 220, 10, 10), 0, 100), window))

    def test_empty_residual_crop_never_includes_ignore_and_writes_empty_label(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "1234567_00001.png"
            picture = np.zeros((320, 640, 3), dtype=np.uint8)
            picture[::3, :320] = 255
            ok, buf = cv2.imencode(".png", picture)
            self.assertTrue(ok)
            path.write_bytes(buf.tobytes())
            source = crops.SourceImage(path, 640, 320, "1234567", (crops.ObjectBox((320, 5, 15, 10),
                                                                                 IGNORE_CLASS, 150),))
            (candidate,) = crops._residual_crops([source], 64)
            self.assertGreater(candidate.residual_mean, 0)
            self.assertEqual(candidate.window, (0, 0, 320, 320))
            self.assertEqual(crops.crop_labels(source.boxes, candidate.window), [])
            (output,) = crops._write_fold(Path(directory) / "output", "train", [candidate])
            label_path = Path(directory) / "output" / output["label"]
            self.assertEqual(label_path.read_bytes(), b"")
            self.assertEqual(output["label_sha256"], crops.sha256(label_path))

    def test_empty_grid_agrees_with_exhaustive_box_intersection(self):
        rng = random.Random(42)
        boxes = tuple(crops.ObjectBox((rng.randrange(941), rng.randrange(521), 5, 25), i % 11, 125)
                      for i in range(25))
        source = crops.SourceImage(Path("1234567_00001.jpg"), 946, 546, "1234567", boxes)
        actual = set(crops.empty_windows(source, 63))
        xx = [*range(0, 626, 63), 626]
        yy = [*range(0, 226, 63), 226]
        expected = {(x, y, x + 320, y + 320) for x in xx for y in yy
                    if not crops.crop_labels(boxes, (x, y, x + 320, y + 320))}
        self.assertEqual(actual, expected)

    def test_augmentation_preserves_existing_ignore_and_ignores_new_edge_fragment(self):
        transform = _SniperPerspective()
        boxes = np.array([[-18, 0, 2, 10], [50, 50, 51, 51], [45, 45, 49, 49], [-8, 0, -2, 10]],
                         dtype=np.float32)
        labels = {"instances": Instances(boxes, np.zeros((0, 0, 2), np.float32),
                                         bbox_format="xyxy", normalized=False),
                  "cls": np.array([[3], [10], [5], [2]], dtype=np.float32)}
        result = transform.apply_instances(labels, dict(M=np.eye(3, dtype=np.float32),
                                                        orig_shape=(320, 320), size=(320, 320)))
        np.testing.assert_array_equal(result["cls"].ravel(), [10, 10, 5])
        np.testing.assert_array_equal(result["instances"].bboxes[0], [0, 0, 2, 10])

    def test_scene_leakage_raises_before_output_creation(self):
        with self.assertRaisesRegex(ValueError, "Scene leakage between train and multires_220: 1234567"):
            crops.assert_scene_disjoint(train={"1234567"}, multires_220={"1234567"}, val={"7654321"})
        with tempfile.TemporaryDirectory() as directory:
            route = Path(directory) / "route_b"
            output = route / "sniper_data"
            args = SimpleNamespace(output=output, train_crops=1, val_crops=1,
                                   negative_fraction=0, negative_step=64, seed=42)
            source = crops.SourceImage(Path("1234567_00001.jpg"), 320, 320, "1234567", ())
            candidate = crops.Crop(source, (0, 0, 320, 320))
            with patch.multiple(crops, OUT=route), patch.object(crops, "load_sources") as load, \
                    patch.object(crops, "_sample_crops", return_value=[candidate]):
                load.return_value = [], [], {"1234567"}, {}
                with self.assertRaisesRegex(ValueError, "Scene leakage"):
                    crops.prepare(args)
            self.assertFalse(route.exists())

    def test_frozen_multires_scene_is_removed_from_both_source_pools(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "runs/stage3/data/visdrone"
            stage4 = root / "runs/stage4/data"
            multires = root / "runs/multiresolution"
            for folder in (data, stage4, multires):
                folder.mkdir(parents=True)
            files = {
                "train_remainder": ["1100001_train.jpg", "9000001_train.jpg", "9000001_sample.jpg"],
                "train_monitor": ["2200002_val.jpg", "9000001_monitor.jpg"],
                "development": ["3300003_dev.jpg"], "parameters": ["4400004_param.jpg"],
                "official_val": ["5500005_val.jpg"], "reserved_train": ["9000001_sample.jpg"],
            }

            def write(path, value):
                path.write_text(json.dumps(value), encoding="utf-8")

            def coco(names):
                return dict(image_root=str(root), images=[dict(id=i, file_name=n, scene_id=n[:7],
                                                              width=640, height=480) for i, n in enumerate(names)],
                            **{key: [] for key in crops.ANNOTATION_KEYS})

            write(data / "splits.json", {"splits": {
                name: dict(files=names, groups=sorted({n[:7] for n in names})) for name, names in files.items()}})
            for name in ("train_monitor", "development", "parameters", "official_val"):
                write(data / f"{name}.json", coco(files[name]))
            write(stage4 / "train_pool.json", coco(files["train_remainder"]))
            write(multires / "parameter-split.json", coco(files["reserved_train"]))
            with patch.multiple(crops, ROOT=root, DATA=data, HELD_OUT=dict.fromkeys(crops.HELD_OUT, 1)):
                train, val, held_out, audit = crops.load_sources()
            self.assertEqual([s.scene for s in train], ["1100001"])
            self.assertEqual([s.scene for s in val], ["2200002"])
            self.assertIn("9000001", held_out)
            self.assertEqual(audit["held_out"]["multires_220"]["stage4_pool_image_overlap"], 1)
            self.assertEqual(audit["held_out"]["multires_220"]["stage4_pool_scene_overlap"], ["9000001"])
            self.assertEqual(audit["excluded_pool_images"], 2)


if __name__ == "__main__":
    unittest.main()
