"""Unit tests for audit_loss_waterfall metrics and monotonicity."""

import math
import unittest

from audit_loss_waterfall import (
    box_ios,
    box_iou,
    compute_waterfall_counts,
    internal_cut_distance,
    is_ghost_suicide_for_gt,
)


class LossWaterfallTests(unittest.TestCase):
    def test_internal_cut_distance_ignores_outer_image_borders(self):
        # Window touches top-left image border (0, 0) and has internal edges at x=320, y=320
        window = [0, 0, 320, 320]
        box_near_outer = [2.0, 3.0, 22.0, 23.0]
        self.assertAlmostEqual(internal_cut_distance(box_near_outer, window, 1000, 800), 297.0)

        box_near_internal = [314.0, 50.0, 320.0, 70.0]
        self.assertAlmostEqual(internal_cut_distance(box_near_internal, window, 1000, 800), 0.0)

        full_image_window = [0, 0, 1000, 800]
        self.assertEqual(internal_cut_distance(box_near_outer, full_image_window, 1000, 800), math.inf)

    def test_box_ios_and_iou(self):
        # Crop box [10, 10, 20, 20] (area 100) inside base box [10, 10, 40, 20] (area 300)
        crop_box = [10, 10, 20, 20]
        base_box = [10, 10, 40, 20]
        self.assertAlmostEqual(box_iou(crop_box, base_box), 100.0 / 300.0)
        self.assertAlmostEqual(box_ios(crop_box, base_box), 1.0)
        self.assertLess(box_iou(crop_box, base_box), 0.5)
        self.assertGreaterEqual(box_ios(crop_box, base_box), 0.6)

    def test_ghost_box_suicide_toy_logic(self):
        gt_xyxy = [100, 100, 110, 110]
        gt_cls = 3
        crop_dets = [{"xyxy": [100, 100, 110, 110], "confidence": 0.65, "class_id": 3}]
        ghost_base = [{"xyxy": [100, 100, 110, 110], "confidence": 0.12, "class_id": 3}]

        # Case 1: suppressed by ghost -> suicide
        is_suicide, ex = is_ghost_suicide_for_gt(
            gt_xyxy, gt_cls, crop_dets, ghost_base, is_matched_after_fuse=False
        )
        self.assertTrue(is_suicide)
        self.assertAlmostEqual(ex["crop_ghost_iou"], 1.0)

        # Case 2: already matched after fuse -> not suicide
        is_suicide_matched, _ = is_ghost_suicide_for_gt(
            gt_xyxy, gt_cls, crop_dets, ghost_base, is_matched_after_fuse=True
        )
        self.assertFalse(is_suicide_matched)

        # Case 3: one matching crop box is NOT blocked by any ghost -> not suicide
        two_crops = crop_dets + [{"xyxy": [100, 100, 108, 110], "confidence": 0.50, "class_id": 3}]
        # ghost at [105, 100, 115, 110] has IoU 50/150=0.333 with [100,100,108,110]? Wait: let's make it disjoint from second crop
        far_ghost = [{"xyxy": [104, 100, 114, 110], "confidence": 0.12, "class_id": 3}]
        # IoU([100,100,110,110], [104,100,114,110]) = 60/140 = 0.428 < 0.5; use [103,100,113,110] -> 70/130=0.538 for first,
        # and for second [100,100,107,110]: inter=40, union=130 -> 0.307 < 0.5
        partial_ghost = [{"xyxy": [103, 100, 113, 110], "confidence": 0.12, "class_id": 3}]
        crops_partial = [
            {"xyxy": [100, 100, 110, 110], "confidence": 0.65, "class_id": 3},
            {"xyxy": [100, 100, 107, 110], "confidence": 0.55, "class_id": 3},
        ]
        is_suicide_partial, _ = is_ghost_suicide_for_gt(
            gt_xyxy, gt_cls, crops_partial, partial_ghost, is_matched_after_fuse=False
        )
        self.assertFalse(is_suicide_partial)

    def test_waterfall_monotonicity(self):
        missed_by_image = {
            1: [
                {"id": 1, "bbox": [10, 10, 10, 10], "category_id": 2},
                {"id": 2, "bbox": [50, 50, 10, 10], "category_id": 2},
                {"id": 3, "bbox": [90, 90, 10, 10], "category_id": 2},
                {"id": 4, "bbox": [200, 200, 10, 10], "category_id": 2},
            ]
        }
        windows_by_image = {1: [[0, 0, 120, 120]]}
        local_by_image = {
            1: [
                [
                    {"xyxy": [10, 10, 20, 20], "confidence": 0.5, "class_id": 1},   # s3a same + s3b work
                    {"xyxy": [50, 50, 60, 60], "confidence": 0.05, "class_id": 1},  # s3a same only
                    {"xyxy": [90, 90, 100, 100], "confidence": 0.4, "class_id": 4}, # s3a wrong cls
                ]
            ]
        }
        wf = compute_waterfall_counts(
            missed_by_image, windows_by_image, local_by_image, budget=2, recovered_count=1
        )
        self.assertEqual(wf["n_missed"], 4)
        self.assertEqual(wf["s2_covered"], 3)
        self.assertEqual(wf["s3a_crop_any_conf_same_cls"], 2)
        self.assertEqual(wf["s3a_crop_any_conf_wrong_cls"], 1)
        self.assertEqual(wf["s3b_crop_work_recognized"], 1)
        self.assertGreaterEqual(wf["n_missed"], wf["s2_covered"])
        self.assertGreaterEqual(wf["s2_covered"], wf["s3a_crop_any_conf_same_cls"])
        self.assertGreaterEqual(wf["s3a_crop_any_conf_same_cls"], wf["s3b_crop_work_recognized"])


if __name__ == "__main__":
    unittest.main()
