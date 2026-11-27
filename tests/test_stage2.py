"""用固定检测器核对图像生成候选、回映及空候选回退。"""

import unittest
from unittest.mock import Mock

import numpy as np

from map_yolo.stage2 import build_merger, residual_detect


class Stage2Tests(unittest.TestCase):
    def setUp(self):
        self.cfg = dict(
            analysis_long_side=32,
            background=dict(method="median", ksize=5),
            residual=dict(color_space="rgb"),
            threshold=dict(method="fixed", threshold=20),
            region_select=dict(min_area=1, max_area=30, merge_gap=0, max_regions=8),
            crop=dict(padding=1, min_side=8),
        )
        self.merge = build_merger(dict(postprocess_type="GREEDYNMM", postprocess_match_threshold=0.5,
                                       postprocess_match_metric="IOS", postprocess_class_agnostic=False))

    def test_flat_image_uses_only_standard_detection(self):
        image = np.zeros((32, 32, 3), np.uint8)
        first = [dict(xyxy=[1, 2, 3, 4], confidence=0.7, class_id=19)]
        predict = Mock(return_value=first)
        result, boxes, (_, residual, mask), count = residual_detect(image, predict, self.merge, self.cfg)
        self.assertEqual((result, boxes, count), (first, [], 0))
        self.assertFalse(residual.any() or mask.any())
        self.assertEqual(predict.call_count, 1)

    def test_crop_predictions_map_back_and_fuse_with_standard_box(self):
        image = np.zeros((32, 32, 3), np.uint8)
        image[10:12, 14:16] = 255
        # 已知图中亮斑产生原图窗口 [11, 7, 19, 15]。第二个框以裁剪为原点。
        first = dict(xyxy=[14, 10, 16, 12], confidence=0.4, class_id=19)
        second = dict(xyxy=[3, 3, 5, 5], confidence=0.8, class_id=19)
        predict = Mock(side_effect=[[first], [second]])
        result, boxes, _, count = residual_detect(image, predict, self.merge, self.cfg)
        self.assertEqual(boxes, [(11, 7, 19, 15)])
        self.assertEqual(count, 1)
        self.assertEqual(predict.call_args.args[0].shape, (8, 8, 3))
        self.assertEqual(result, [{**first, "confidence": 0.8}])
