"""以手算尺度、匹配和 COCO AP 为尺度评价设置边界回归。"""

from importlib.util import find_spec
import json
import unittest

from map_yolo.scale_metrics import analyze_scales, effective_scales


def labels_for(boxes, *, width=100, height=100):
    return dict(
        images=[dict(id=1, width=width, height=height)],
        categories=[dict(id=4, name="car"), dict(id=6, name="truck")],
        annotations=[dict(id=index, image_id=1, category_id=4, bbox=box,
                          area=box[2] * box[3], iscrowd=0)
                     for index, box in enumerate(boxes)],
    )


def prediction(box, *, score=0.9, category_id=4):
    x, y, w, h = box
    return dict(xyxy=[x, y, x + w, y + h], confidence=score, class_id=category_id)


@unittest.skipUnless(find_spec("pycocotools") is not None, "尺度评价需要 COCO 工具")
class ScaleTests(unittest.TestCase):
    def test_one_true_box_falls_in_the_right_bin_and_fp_uses_own_scale(self):
        target = [3, 5, 4, 4]
        operating = {1: [prediction([10, 10, 3, 3], score=0.99), prediction(target)]}
        summary, objects = analyze_scales(labels_for([target]), operating, operating, imgsz=100)
        left, right = summary["bins"][1:3]
        self.assertEqual((left["lower_px"], left["upper_px"]), (2, 4))
        self.assertEqual((left["ground_truth_count"], left["true_positives"], left["false_positives"]), (0, 0, 1))
        self.assertIsNone(left["ap50"])
        self.assertEqual((right["ground_truth_count"], right["true_positives"], right["false_positives"]), (1, 1, 0))
        self.assertAlmostEqual(right["ap50_95"], 1)
        self.assertAlmostEqual(summary["overall"]["ap50_95"], 0.5)
        self.assertEqual(objects[0]["annotation_id"], 0)
        self.assertEqual(objects[0]["equivalent_side_px"], 4)
        self.assertEqual(objects[0]["matched_iou"], 1)
        self.assertEqual(right["score_distribution"]["operating_matched"]["median"], 0.9)
        json.dumps((summary, objects), allow_nan=False)

    def test_matched_other_bin_target_does_not_count_as_false_positive(self):
        small = [10, 10, 4, 4]
        large = [50, 50, 8, 8]
        # 这条真实匹配的预测比 8px 略小，匹配到的是下一个区间中的真值。
        matched_across_boundary = prediction([50, 50, 7.8, 7.8], score=0.95)
        dets = {1: [matched_across_boundary, prediction(small)]}
        summary, _ = analyze_scales(labels_for([small, large]), dets, dets, imgsz=100)
        first, second = summary["bins"][2:4]
        self.assertEqual(first["false_positives"], 0)
        self.assertEqual(first["ignored_predictions"], 1)
        self.assertAlmostEqual(first["ap50_95"], 1)
        self.assertEqual(second["ground_truth_count"], 1)
        self.assertEqual(second["true_positives"], 1)
        self.assertAlmostEqual(second["ap50_95"], 1)

    def test_rectangular_letterbox_uses_actual_rounded_axes(self):
        labels = labels_for([[10, 20, 10, 8]], width=1000, height=336)
        _, objects = analyze_scales(labels, {}, None, imgsz=640)
        sx, sy = effective_scales(1000, 336, 640)
        self.assertEqual(sx, 0.64)
        self.assertEqual(sy, 215 / 336)
        self.assertAlmostEqual(objects[0]["width_px"], 6.4)
        self.assertAlmostEqual(objects[0]["height_px"], 8 * 215 / 336)
        self.assertEqual(objects[0]["short_side_px"], objects[0]["height_px"])
        self.assertIsNone(objects[0]["ap_matched"])

    def test_threshold_and_low_confidence_miss_distribution(self):
        squares = [[5, 5, 2, 2], [8, 10, 8, 8], [20, 20, 16, 16], [50, 50, 32, 32]]
        work = {1: [prediction(squares[1]), prediction(squares[3])]}
        low = {1: [*work[1], prediction(squares[0], score=0.1)]}
        summary, objects = analyze_scales(labels_for(squares), work, low, imgsz=100, thresholds=(8,))
        threshold, = summary["thresholds"]
        self.assertEqual((threshold["below_gt"], threshold["below_missed"], threshold["above_missed"]), (1, 1, 1))
        self.assertAlmostEqual(threshold["above_recall"], 2 / 3)
        self.assertEqual(threshold["balanced_accuracy"], 0.75)
        self.assertFalse(objects[0]["matched"])
        self.assertEqual(objects[0]["ap_matched_confidence"], 0.1)
        self.assertIsNone(objects[2]["ap_matched_confidence"])
        scores = summary["score_distribution"]["ap_scores_for_operating_missed"]
        self.assertEqual((scores["count"], scores["missing"], scores["median"]), (1, 1, 0.1))
        per_bin = summary["bins"][1]["score_distribution"]
        self.assertEqual(per_bin["ap_scores_for_operating_missed"]["median"], 0.1)

    def test_ap_cap_is_separate_from_operating_limit_and_recall(self):
        gold = [[5, 5, 4, 4], [20, 20, 6, 6]]
        operating = {1: [prediction(row) for row in gold]}
        summary, objects = analyze_scales(labels_for(gold), operating, operating, imgsz=100, max_detections=1)
        self.assertEqual(summary["overall"]["recall"], 1)
        self.assertAlmostEqual(summary["overall"]["ap50"], 51 / 101)
        self.assertEqual(sum(row["ap_matched"] for row in objects), 1)
        self.assertIsNone(summary["thresholds"][0]["balanced_accuracy"])

    def test_no_targets_and_ignore_class_handling(self):
        labels = labels_for([[10, 10, 9, 9]])
        labels["annotations"][0]["iscrowd"] = 1
        op = {1: [prediction([11, 11, 8, 8]), prediction([11, 11, 8, 8], category_id=6)]}
        summary, objects = analyze_scales(labels, op, op, imgsz=100)
        self.assertEqual(objects, [])
        self.assertEqual(summary["overall"]["ignored_predictions"], 1)
        self.assertEqual(summary["overall"]["false_positives"], 1)
        self.assertIsNone(summary["overall"]["recall"])
        self.assertIsNone(summary["overall"]["ap50"])


if __name__ == "__main__":
    unittest.main()
