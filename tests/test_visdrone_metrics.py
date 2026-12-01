"""核对类别重映射、官方栅格忽略区和 COCO 工作点的连接。"""

from copy import deepcopy
from importlib.util import find_spec
import unittest

from map_yolo.evaluation import evaluate_method
from map_yolo.visdrone_metrics import (
    COCO80_TO_VISDRONE, EXPECTED_COCO80_NAMES, prepare_visdrone_evaluation, validate_weight_names,
)


def annotation(index, category, xywh, *, image_id=1):
    return dict(id=index, image_id=image_id, category_id=category, raw_bbox=xywh, bbox=xywh,
                area=xywh[2] * xywh[3], iscrowd=0)


def prediction(category, xyxy):
    return dict(class_id=category, xyxy=xyxy, confidence=0.9)


class VisDroneEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.labels = dict(
            images=[dict(id=1, width=40, height=40), dict(id=2, width=40, height=40)],
            categories=[dict(id=n, name=str(n)) for n in range(1, 11)],
            annotations=[],
            ignored_regions=[],
            ignored_annotations=[],
            other_annotations=[],
        )

    def test_stock_weight_names_and_id_collisions(self):
        validate_weight_names(EXPECTED_COCO80_NAMES)
        with self.assertRaisesRegex(ValueError, "bicycle"):
            validate_weight_names({**EXPECTED_COCO80_NAMES, 1: "pedestrian"})
        # 原模型的 4 是飞机而非 VisDrone 的 car。重映射前先过滤未支持的类别。
        dets = {1: [prediction(n, [1, 1, 4, 4]) for n in [4, 2, 0, 5, 1, 7, 3, 9]]}
        coco, filtered, audit = prepare_visdrone_evaluation(self.labels, {"op": dets})
        self.assertEqual([row["id"] for row in coco["categories"]], [3, 4, 6, 9, 10])
        self.assertEqual([row["class_id"] for row in filtered["op"][1]], [4, 9, 3, 6, 10])
        self.assertEqual(audit["methods"]["op"]["excluded_category_predictions"], 3)
        self.assertEqual(audit["category_id_map"], COCO80_TO_VISDRONE)

    def test_category_zero_union_filters_both_labels_and_predictions(self):
        # 官方为左、上、宽、高含两端填栅格。下面两个区域分别覆盖 30% 和 20%。
        self.labels["ignored_regions"] = [
            annotation(1, 0, [4, 4, 2, 9]),
            annotation(2, 0, [8, 4, 1, 9]),
            annotation(3, 0, [4, 4, 2, 9]),  # 重复区域只能计一次
        ]
        first = annotation(4, 4, [3, 3, 10, 10])
        outside = annotation(5, 4, [25, 20, 10, 10])
        other_image = annotation(6, 4, [3, 3, 10, 10], image_id=2)
        self.labels["annotations"] = [first, outside, other_image]
        dets = {1: [prediction(2, [3, 3, 13, 13]), prediction(2, [25, 20, 35, 30])],
                2: [prediction(2, [3, 3, 13, 13])]}
        labels_before = deepcopy(self.labels)
        predictions_before = deepcopy(dets)
        coco, filtered, audit = prepare_visdrone_evaluation(self.labels, {"op": dets})
        self.assertEqual([row["id"] for row in coco["annotations"]], [5, 6])
        self.assertEqual(len(filtered["op"][1]), 1)
        self.assertEqual(len(filtered["op"][2]), 1)
        self.assertEqual(audit["methods"]["op"]["excluded_region_predictions"], 1)
        self.assertEqual(audit["excluded_region_annotations"], 1)
        self.assertEqual(self.labels, labels_before)
        self.assertEqual(dets, predictions_before)

        self.labels["ignored_regions"].pop(1)
        coco, filtered, audit = prepare_visdrone_evaluation(self.labels, {"op": dets})
        self.assertEqual(len(coco["annotations"]), 3)
        self.assertEqual(audit["methods"]["op"]["excluded_region_predictions"], 0)

    def test_matlab_rounding_and_different_annotation_fates(self):
        self.labels["ignored_regions"] = [annotation(1, 0, [4, 4, 4, 9])]
        self.labels["ignored_annotations"] = [annotation(2, 4, [20, 12, 5, 5])]
        self.labels["other_annotations"] = [annotation(3, 11, [25, 12, 5, 5])]
        self.labels["annotations"] = [annotation(4, 4, [30, 12, 5, 5])]
        dets = {1: [prediction(2, [2.5, 2.5, 12, 12]),
                    prediction(2, [20, 12, 25, 17]), prediction(2, [25, 12, 30, 17]),
                    prediction(2, [30, 12, 35, 17]), prediction(7, [20, 12, 25, 17])]}
        coco, filtered, audit = prepare_visdrone_evaluation(self.labels, {"op": dets})
        self.assertEqual(audit["retained_class_ignore_annotations"], 1)
        self.assertEqual(audit["other_annotation_count"], 1)
        self.assertEqual(audit["methods"]["op"]["excluded_region_predictions"], 1)
        # score=0 的目标只吸收同类重叠框，others 不形成类无关区域。
        op = evaluate_method(coco, filtered["op"], None, iou_threshold=0.5)
        self.assertEqual(op["ground_truth_count"], 1)
        self.assertEqual(op["ignored_predictions_count"], 1)
        self.assertEqual((op["true_positives"], op["false_positives"], op["false_negatives"]), (1, 2, 0))

    @unittest.skipUnless(find_spec("pycocotools") is not None, "需要 COCO 评价器")
    def test_same_filtered_payload_runs_coco_ap(self):
        self.labels["ignored_regions"] = [annotation(1, 0, [4, 4, 10, 10])]
        self.labels["annotations"] = [annotation(2, 3, [23, 20, 10, 10])]
        assigned = {1: [prediction(1, [3, 3, 13, 13]), prediction(1, [23, 20, 33, 30])]}
        coco, filtered, audit = prepare_visdrone_evaluation(self.labels, {"AP": assigned, "operating": assigned})
        self.assertEqual(audit["methods"]["AP"]["excluded_region_predictions"], 1)
        result = evaluate_method(coco, filtered["operating"], filtered["AP"], iou_threshold=0.5)
        self.assertAlmostEqual(result["ap50"], 1)
        self.assertAlmostEqual(result["ap50_95"], 1)
        self.assertAlmostEqual(result["ap_small"], 1)

    def test_invalid_mapping_or_image_fail_before_evaluation(self):
        with self.assertRaisesRegex(ValueError, "正式类别"):
            prepare_visdrone_evaluation(self.labels, {}, category_id_map={1: 11})
        with self.assertRaisesRegex(ValueError, "未知图像编号"):
            prepare_visdrone_evaluation(self.labels, {"op": {3: []}})
        with self.assertRaisesRegex(ValueError, "越界"):
            prepare_visdrone_evaluation(self.labels, {"op": {1: [prediction(2, [2, 2, 50, 50])]}})


if __name__ == "__main__":
    unittest.main()
