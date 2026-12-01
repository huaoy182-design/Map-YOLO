"""验证 Oracle 配对统计与原始候选框的独立复核。"""

import copy
import unittest

from map_yolo.oracle_summary import summarize_oracle


def target(identity, image, extent, before, predictions):
    """构造单个可手算的配对案例。"""
    detections = [{"xyxy": [10, 10, 20, 20], "confidence": score, "class_id": kind}
                  for kind, score in predictions]
    score = max((detection["confidence"] for detection in detections
                 if detection["class_id"] == 1), default=0)
    return dict(
        image_id=image, annotation_id=identity, category_id=1, width=240, height=240,
        gt_xyxy=[10, 10, 20, 20],
        baseline=dict(equivalent_side_px=extent, work_matched=before, ap_matched=before),
        crops=[dict(side=160, crop_xyxy=[0, 0, 160, 160],
                    target_intersection_over_gt=1, target_size={"equivalent_side_px": 40.0},
                    work_matched=score > 0.25, ap_matched=score > 0.001, detections=detections)],
    )


class OracleSummaryTests(unittest.TestCase):
    def test_paired_new_lost_and_image_bootstrap(self):
        rows = [
            target(1, 1, 7, False, [(1, 0.30)]),
            target(2, 1, 11, False, [(1, 0.40)]),
            target(3, 2, 3, True, []),
        ]
        report = summarize_oracle(rows, [160])
        tiny = report["tiny"]["sides"][0]["work"]
        self.assertEqual((tiny["new_matches"], tiny["lost_matches"]), (2, 1))
        self.assertAlmostEqual(tiny["paired_recall_difference"], 1 / 3)
        self.assertEqual(tiny["ci95"], [-1.0, 1.0])
        self.assertEqual(report["tiny"]["image_count"], 2)
        self.assertTrue(report["tiny"]["sparse_image_clusters"])

    def test_size_threshold_low_score_and_class_diagnostics(self):
        rows = [
            target(1, 1, 9, False, [(1, 0.22), (2, 0.60)]),
            target(2, 2, 12, False, [(1, 0.60)]),
        ]
        report = summarize_oracle(rows, [160])
        self.assertEqual(report["exact_threshold_count"], 1)
        self.assertEqual(report["tiny"]["target_count"], 1)
        self.assertEqual(report["tiny_inclusive"]["target_count"], 2)
        tiny = report["tiny"]["sides"][0]
        self.assertEqual(tiny["work"]["crop_matched"], 0)
        self.assertEqual(tiny["low"]["crop_matched"], 1)
        self.assertEqual(tiny["diagnostics"]["work_localized_wrong_class"], 1)
        self.assertEqual(tiny["diagnostics"]["low_score_only_correct_class"], 1)
        self.assertIsNone(report["bins"][0]["sides"][0]["work"]["crop_recall"])
        self.assertEqual(tiny["work"]["ci95"], [None, None])

    def test_recorded_flags_must_agree_with_boxes_and_target_pairs_unique(self):
        row = target(1, 1, 5, False, [(1, 0.25)])
        self.assertEqual(summarize_oracle([row], [160])["all"]["sides"][0]["work"]["crop_matched"], 0)
        bad = copy.deepcopy(row)
        bad["crops"][0]["work_matched"] = True
        with self.assertRaisesRegex(ValueError, "匹配状态"):
            summarize_oracle([bad], [160])
        with self.assertRaisesRegex(ValueError, "重复目标"):
            summarize_oracle([row, row], [160])
        with self.assertRaisesRegex(ValueError, "裁剪尺寸不全"):
            summarize_oracle([row], [160, 320])

    def test_invalid_crop_or_prediction_bounds_are_rejected(self):
        for key in ("crop_xyxy", "xyxy"):
            row = target(1, 1, 7, False, [(1, 0.30)])
            crop = row["crops"][0]
            if key == "crop_xyxy":
                crop[key][2] = 241
            else:
                crop["detections"][0][key][2] = 161
            with self.assertRaisesRegex(ValueError, "无效"):
                summarize_oracle([row], [160])
