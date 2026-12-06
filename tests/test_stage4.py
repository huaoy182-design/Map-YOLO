"""第四阶段：召回评价匹配、Soft-NMS、损失开关等价性、忽略锚点屏蔽、环境扰动的单元测试。"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from map_yolo.corruptions import KINDS, corrupt_eval  # noqa: E402
from map_yolo.recall_metrics import _greedy, false_positives, match_split, recall_at  # noqa: E402


def _gt(anns, crowd=(), regions=()):
    return dict(images=[dict(id=1, file_name="a.jpg", width=200, height=100)],
                categories=[dict(id=i, name=str(i)) for i in range(1, 11)],
                annotations=[dict(id=k + 1, image_id=1, category_id=c, bbox=b, raw_bbox=b, area=b[2] * b[3],
                                  iscrowd=0, occlusion=0, truncation=0) for k, (c, b) in enumerate(anns)],
                ignored_annotations=[dict(id=100 + k, image_id=1, category_id=c, bbox=b, raw_bbox=b,
                                          area=b[2] * b[3], iscrowd=1) for k, (c, b) in enumerate(crowd)],
                ignored_regions=[dict(id=200 + k, image_id=1, category_id=0, bbox=b, raw_bbox=b)
                                 for k, b in enumerate(regions)],
                other_annotations=[])


class MatchTest(unittest.TestCase):
    def test_prefix_property_and_modes(self):
        gt = _gt([(4, [10, 10, 20, 20]), (1, [100, 10, 10, 20])])
        preds = {1: np.array([[10, 10, 30, 30, 0.9, 3],     # car → 正确
                              [100, 10, 110, 30, 0.6, 3],   # 位置对、类别错（应为 pedestrian=0）
                              [150, 50, 160, 60, 0.3, 0]], np.float32)}  # FP
        objs, imgs = match_split(gt, preds)
        car, ped = sorted(objs, key=lambda o: o["category_id"], reverse=True)
        self.assertAlmostEqual(car["conf_cls"], 0.9, places=5)
        self.assertIsNone(ped["conf_cls"])
        self.assertAlmostEqual(ped["conf_any"], 0.6, places=5)
        self.assertEqual(recall_at(objs, 0.5, mode="any")["hit"], 2)
        self.assertEqual(recall_at(objs, 0.7, mode="any")["hit"], 1)
        self.assertEqual(false_positives(imgs, 0.25, mode="any")["fp"], 1)
        self.assertEqual(false_positives(imgs, 0.25, mode="cls")["fp"], 2)

    def test_crowd_absorbs_and_region_excludes(self):
        gt = _gt([(4, [10, 10, 20, 20])], crowd=[(4, [60, 10, 40, 40])], regions=[[150, 0, 50, 100]])
        preds = {1: np.array([[65, 15, 85, 35, 0.8, 3],      # 落在同类 crowd 内 → 忽略
                              [160, 10, 180, 30, 0.7, 3]], np.float32)}  # 落在 0 类区域 → 预先排除
        objs, imgs = match_split(gt, preds)
        self.assertEqual(false_positives(imgs, 0.1, mode="cls")["fp"], 0)
        self.assertEqual(recall_at(objs, 0.1)["hit"], 0)

    def test_greedy_highest_iou(self):
        pb = np.array([[0, 0, 10, 10]], float)
        gb = np.array([[0, 0, 9, 10], [0, 0, 10, 10]], float)
        m, st = _greedy(pb, np.array([1]), gb, np.array([1, 1]), np.zeros((0, 4)), np.zeros(0), 0.5, True)
        self.assertEqual(list(m), [-1, 0])
        self.assertEqual(list(st), [1])


class SoftNmsTest(unittest.TestCase):
    def test_gaussian_decay(self):
        import torch
        from map_yolo.stage1 import soft_nms
        b = torch.tensor([[0, 0, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]], dtype=torch.float32)
        s = torch.tensor([0.9, 0.8, 0.7])
        sc, idx = soft_nms(b, s, sigma=0.5, score_thr=0.001)
        self.assertEqual(idx.tolist(), [0, 2, 1])
        self.assertAlmostEqual(float(sc[2]), 0.8 * np.exp(-1 / 0.5), places=5)


class LossTest(unittest.TestCase):
    def _model(self):
        import torch
        from ultralytics.nn.tasks import DetectionModel
        torch.manual_seed(0)
        m = DetectionModel("yolo26n.yaml", nc=10, verbose=False)
        m.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, epochs=10)
        return m

    def _batch(self, with_ignore):
        import torch
        cls = [[3], [0], [5]] + ([[10]] if with_ignore else [])
        boxes = [[0.3, 0.3, 0.2, 0.2], [0.6, 0.6, 0.05, 0.05], [0.5, 0.5, 0.4, 0.3]]
        boxes += [[0.8, 0.2, 0.3, 0.3]] if with_ignore else []
        return dict(cls=torch.tensor(cls, dtype=torch.float32), bboxes=torch.tensor(boxes),
                    batch_idx=torch.tensor([0, 0, 1] + ([1] if with_ignore else []), dtype=torch.float32))

    def test_default_equals_original(self):
        import torch
        from ultralytics.utils.loss import v8DetectionLoss
        from map_yolo.stage1_train import RecallConfig, RecallLoss
        m = self._model().train()
        preds = m(torch.rand(2, 3, 256, 256))["one2many"]
        b = self._batch(False)
        a = v8DetectionLoss(m).loss(preds, b)[0]
        r = RecallLoss(m, cfg=RecallConfig()).loss(preds, b)[0]
        self.assertTrue(torch.allclose(a, r, rtol=1e-5, atol=1e-6))
        # 关闭忽略区时，类别 10 的行被丢弃，结果与不含该行一致（第三阶段口径）。
        r2 = RecallLoss(m, cfg=RecallConfig()).loss(preds, self._batch(True))[0]
        self.assertTrue(torch.allclose(a, r2, rtol=1e-5, atol=1e-6))

    def test_ignore_reduces_negative_loss_only(self):
        import torch
        from map_yolo.stage1_train import RecallConfig, RecallLoss
        m = self._model().train()
        preds = m(torch.rand(2, 3, 256, 256))["one2many"]
        base = RecallLoss(m, cfg=RecallConfig()).loss(preds, self._batch(True))[0]
        ign = RecallLoss(m, cfg=RecallConfig(use_ignore_regions=True)).loss(preds, self._batch(True))[0]
        self.assertLess(float(ign[1]), float(base[1]))      # 分类负损失减少
        self.assertTrue(torch.allclose(ign[0], base[0]))     # 框损失不变
        tiny = RecallLoss(m, cfg=RecallConfig(tiny_ignore_px=20)).loss(preds, self._batch(False))[0]
        self.assertFalse(torch.allclose(tiny, base))
        w = RecallLoss(m, cfg=RecallConfig(size_weight=(8, 64, 2.0))).loss(preds, self._batch(False))[0]
        self.assertGreater(float(w[0]), float(base[0]))

    def test_tiny_ignore_covers_assignment_grid_when_box_has_no_anchor_center(self):
        import torch
        from map_yolo.stage1_train import RecallConfig, RecallLoss
        m = self._model().train()
        preds = m(torch.rand(2, 3, 256, 256))['one2many']
        # 中心在 (32, 32) 的 2×2 框落在所有检测层的网格缝里。
        batch = self._batch(False)
        batch['bboxes'][1] = torch.tensor([32 / 256, 32 / 256, 2 / 256, 2 / 256])
        legacy = RecallLoss(m, cfg=RecallConfig(tiny_ignore_px=9.6)).loss(preds, batch)[0]
        corrected = RecallLoss(m, cfg=RecallConfig(tiny_ignore_px=9.6, tiny_ignore_assignment_region=True))
        loss = corrected.loss(preds, batch)[0]
        self.assertLess(float(loss[1]), float(legacy[1]))
        torch.testing.assert_close(loss[[0, 2]], legacy[[0, 2]])


class CorruptionTest(unittest.TestCase):
    def test_deterministic(self):
        img = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)
        for kind in KINDS:
            a = corrupt_eval(img, kind, 7, boxes=[[10, 10, 30, 30]])
            b = corrupt_eval(img, kind, 7, boxes=[[10, 10, 30, 30]])
            self.assertEqual(a.shape, img.shape)
            self.assertEqual(a.dtype, np.uint8)
            self.assertTrue(np.array_equal(a, b), kind)


class InterfaceTest(unittest.TestCase):
    def test_low_confidence_detection_and_suspect_cannot_create_mask(self):
        from map_yolo.stage1_interface import build_output
        dets = np.array([[10, 10, 50, 50, 0.1, 3], [60, 10, 65, 15, 0.2, 3],
                         [80, 10, 120, 50, 0.5, 3]], dtype=np.float32)
        out = build_output(dets, (100, 640), 512, reliable_conf=0.35, suspect_conf=0.125,
                           operating=dict(tau_large=0.075, tau_small=0.4))
        self.assertEqual(len(out['operating_detections']), 2)
        self.assertEqual(len(out['suspect_regions']), 1)
        self.assertEqual(len(out['detections']), 1)
        self.assertFalse(out['reliable_mask'][:, :80].any())
        self.assertTrue(out['reliable_mask'][25, 100])


if __name__ == "__main__":
    unittest.main()
