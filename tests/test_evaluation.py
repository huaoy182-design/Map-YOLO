"""验证评估口径。标注为手工构造的已知边界，不用于实际实验。"""

import unittest
from importlib.util import find_spec

from map_yolo.evaluation import evaluate_candidate_regions, evaluate_method, evaluate_recoveries


requires_coco = unittest.skipUnless(
    find_spec("pycocotools") is not None, "COCO AP 测试需要第二阶段依赖 pycocotools"
)


def annotation(ann_id, image_id, box, *, category=19, crowd=0):
    return dict(id=ann_id, image_id=image_id, category_id=category, bbox=box,
                area=box[2] * box[3], iscrowd=crowd)


def prediction(box, *, category=19, confidence=0.9):
    return dict(xyxy=box, class_id=category, confidence=confidence)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.labels = dict(
            images=[dict(id=n, width=100, height=100) for n in (1, 2)],
            categories=[dict(id=19, name="cow")],
            annotations=[
                annotation(0, 1, [0, 0, 20, 20]),
                annotation(1, 1, [40, 40, 40, 40]),
            ],
        )
        self.small = prediction([0, 0, 20, 20])
        self.large = prediction([40, 40, 80, 80])

    def test_candidate_counts_single_crop_overlap_per_object(self):
        # 第一个标注由两个半框共同覆盖，各自覆盖率只有一半。
        regions = {1: [[0, 0, 10, 20], [10, 0, 20, 20], [40, 40, 70, 80]]}
        result = evaluate_candidate_regions(self.labels, regions, coverage_threshold=0.75)
        self.assertEqual(result["ground_truth_count"], 2)
        self.assertEqual(result["covered_ground_truth_count"], 1)
        self.assertEqual(result["candidate_recall"], 0.5)
        self.assertEqual(evaluate_candidate_regions(self.labels, regions, coverage_threshold=1)["candidate_recall"], 0)

    def test_recovery_tracks_annotation_ids_and_lost_old_matches(self):
        low_res = {1: [self.small]}
        adaptive = {1: [self.large, self.large, prediction(self.small["xyxy"], category=14)]}
        result = evaluate_recoveries(self.labels, low_res, adaptive, iou_threshold=0.5)
        self.assertEqual(result["low_res_matched_count"], 1)
        self.assertEqual(result["adaptive_matched_count"], 1)
        self.assertEqual(result["low_res_missed_count"], 1)
        self.assertEqual(result["recovery_rate"], 1)
        self.assertEqual(result["recovered_annotation_ids"], [1])
        self.assertEqual(result["lost_count"], 1)
        result = evaluate_recoveries(self.labels, {1: [self.small, self.large]}, adaptive, iou_threshold=0.5)
        self.assertIsNone(result["recovery_rate"])

    def test_operating_point_scope_duplicates_and_wrong_image(self):
        partial = prediction([40, 40, 60, 60])
        other_class = prediction([40, 40, 80, 80], category=14)
        operating = {1: [self.small, self.small, partial, other_class], 2: [self.small]}
        result = evaluate_method(self.labels, operating, None, iou_threshold=0.5)
        self.assertEqual(result["predictions_count"], 4)
        self.assertEqual(result["out_of_scope_predictions_count"], 1)
        self.assertEqual((result["true_positives"], result["false_positives"], result["false_negatives"]), (1, 3, 1))
        self.assertEqual(result["precision"], 0.25)
        self.assertEqual(result["recall"], 0.5)
        self.assertIsNone(result["ap50"])

    @requires_coco
    def test_real_coco_ap_distinguishes_small_area_and_proposal_limit(self):
        # 保留一个高分目标时，全部标注的召回率最多只有 0.5。
        low_conf = {1: [self.small, prediction(self.large["xyxy"], confidence=0.001)]}
        limited = evaluate_method(self.labels, {}, low_conf, iou_threshold=0.5, max_detections=1)
        self.assertAlmostEqual(limited["ap50"], 51 / 101)
        self.assertAlmostEqual(limited["ap50_95"], 51 / 101)
        self.assertAlmostEqual(limited["ap_small"], 1)
        complete = evaluate_method(self.labels, {}, low_conf, iou_threshold=0.5)
        self.assertAlmostEqual(complete["ap50"], 1)
        self.assertAlmostEqual(complete["ap50_95"], 1)
        self.assertAlmostEqual(complete["ap_small"], 1)
        self.assertEqual(complete["ap_predictions_count"], 2)
        self.assertEqual(complete["small_ground_truth_count"], 1)

    @requires_coco
    def test_no_selected_category_predictions_is_zero_ap_with_labels(self):
        predictions = {1: [prediction([0, 0, 20, 20], category=14)]}
        result = evaluate_method(self.labels, predictions, predictions, iou_threshold=0.5)
        self.assertIsNone(result["precision"])
        self.assertEqual(result["recall"], 0)
        self.assertEqual(result["ap50"], 0)
        self.assertEqual(result["ap50_95"], 0)
        self.assertEqual(result["ap_small"], 0)
        self.assertEqual(result["ap_out_of_scope_predictions_count"], 1)

    @requires_coco
    def test_ap_distinguishes_single_iou_threshold_from_all_thresholds(self):
        self.labels["annotations"].pop()
        half_box = {1: [prediction([0, 0, 10, 20])]}
        metrics = evaluate_method(self.labels, half_box, half_box, iou_threshold=0.5)
        self.assertAlmostEqual(metrics["ap50"], 1)
        self.assertAlmostEqual(metrics["ap50_95"], 0.1)
        self.assertAlmostEqual(metrics["ap_small"], 0.1)

    def test_absent_labels_give_null_metrics(self):
        result = evaluate_method(None, {}, None, iou_threshold=0.5)
        self.assertIsNone(result["ground_truth_count"])
        self.assertIsNone(result["ap50"])
        self.assertIsNone(evaluate_candidate_regions(None, {}, coverage_threshold=0.5)["candidate_recall"])
        self.assertIsNone(evaluate_recoveries(None, {}, {}, iou_threshold=0.5)["recovered_count"])

    @requires_coco
    def test_ap_small_without_small_objects_is_null(self):
        self.labels["annotations"].pop(0)
        result = evaluate_method(self.labels, {1: [self.large]}, {1: [self.large]}, iou_threshold=0.5)
        self.assertEqual(result["small_ground_truth_count"], 0)
        self.assertIsNone(result["ap_small"])
        self.assertAlmostEqual(result["ap50_95"], 1)

    def test_crowd_is_ignored_and_explicit_category_mapping(self):
        self.labels["annotations"].append(annotation(3, 2, [0, 0, 40, 40], crowd=1))
        detections = {1: [prediction([0, 0, 20, 20], category=30), self.large], 2: [self.small]}
        result = evaluate_method(self.labels, detections, None, iou_threshold=0.5, category_id_map={30: 19})
        self.assertEqual(result["ground_truth_count"], 2)
        self.assertEqual(result["predictions_count"], 3)
        self.assertEqual(result["ignored_predictions_count"], 1)
        self.assertEqual(result["precision"], 1)

    def test_misregistered_image_and_invalid_coordinates_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "图像编号"):
            evaluate_method(self.labels, {3: [self.small]}, None, iou_threshold=0.5)
        with self.assertRaisesRegex(ValueError, "超出图像"):
            evaluate_candidate_regions(self.labels, {1: [[99, 99, 101, 101]]}, coverage_threshold=1)


if __name__ == "__main__":
    unittest.main()
