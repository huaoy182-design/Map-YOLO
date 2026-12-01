"""用简明几何示例验证候选优先级和保留全图输出的融合约束。"""

import unittest

from map_yolo.dual_branch import fuse_preserving, prioritize


def _proposal(box, size, score):
    return {"source_box": box, "box": [0, 0, 100, 100], "effective_px": size, "score": score}


def _detection(box, score, category=3):
    return {"xyxy": box, "confidence": score, "class_id": category}


class PriorityTests(unittest.TestCase):
    settings = dict(tiny_px=12, reliable_conf=0.6, coverage=0.5, budget=8)

    def test_tiny_first_and_other_candidates_fill_budget(self):
        borderline = _proposal([30, 30, 40, 40], size=12, score=100)
        second_tiny = _proposal([10, 10, 12, 12], size=2, score=8)
        first_tiny = _proposal([0, 0, 8, 8], size=8, score=9)
        tie_tiny = _proposal([15, 15, 17, 17], size=2, score=8)
        large = _proposal([40, 40, 55, 55], size=15, score=99)
        candidates = [borderline, second_tiny, first_tiny, tie_tiny, large]
        selected = prioritize(candidates, [], **dict(self.settings, budget=4))
        self.assertEqual(selected, [first_tiny, second_tiny, tie_tiny, borderline])
        self.assertIs(selected[3], borderline)
        ranked = prioritize(candidates, [], **dict(self.settings, budget=2, prefer_tiny=False))
        self.assertEqual(ranked, [borderline, large])

    def test_tight_box_coverage_and_score_must_both_reach_threshold(self):
        covered = _proposal([10, 10, 20, 20], size=8, score=9)
        unsure = _proposal([30, 10, 40, 20], size=8, score=8)
        partial = _proposal([50, 10, 60, 20], size=8, score=7)
        detections = [
            _detection([10, 10, 15, 20], 0.6),
            _detection([30, 10, 40, 20], 0.59),
            _detection([50, 10, 54, 20], 0.9),
            _detection([56, 10, 60, 20], 0.9),
        ]
        chosen = prioritize([covered, unsure, partial], detections, **self.settings)
        self.assertEqual(chosen, [unsure, partial])

    def test_empty_and_zero_budget(self):
        proposal = _proposal([0, 0, 2, 2], size=2, score=1)
        self.assertEqual(prioritize([proposal], [], **dict(self.settings, budget=0)), [])
        self.assertEqual(prioritize([], [], **self.settings), [])


class FusionTests(unittest.TestCase):
    def test_preserves_base_even_with_higher_scored_duplicate(self):
        first = _detection([0, 0, 6, 4], 0.1)
        second = _detection([0, 0, 6, 4], 0.2)
        overlapping = _detection([2, 0, 8, 4], 0.99)  # 与全图框的 IoU 恰好为 0.5。
        different_class = _detection([0, 0, 6, 4], 0.8, category=4)
        fused = fuse_preserving([first, second], [overlapping, different_class], iou_threshold=0.5, max_det=5)
        self.assertEqual(fused, [first, second, different_class])
        self.assertIs(fused[0], first)
        self.assertIs(fused[1], second)

    def test_crop_duplicates_rank_stably_and_count_against_new_cap(self):
        base = _detection([60, 60, 61, 61], 0.1)
        low = _detection([10, 10, 16, 16], 0.6)
        tie_first = _detection([10, 10, 16, 16], 0.9)
        tie_second = _detection([11, 11, 17, 17], 0.9)
        disjoint = _detection([20, 20, 26, 26], 0.8)
        recovered = [low, tie_first, tie_second, disjoint]
        fused = fuse_preserving([base], recovered, iou_threshold=0.5, max_det=3)
        self.assertEqual(fused, [base, tie_first, disjoint])
        self.assertEqual(recovered, [low, tie_first, tie_second, disjoint])

    def test_cap_cannot_delete_baseline(self):
        base = [_detection([0, 0, 6, 4], 0.1), _detection([8, 0, 10, 4], 0.2)]
        extra = _detection([20, 0, 22, 4], 0.9)
        self.assertEqual(fuse_preserving(base, [extra], iou_threshold=0.5, max_det=1), base)
        self.assertEqual(fuse_preserving([], [], iou_threshold=0.5, max_det=0), [])

    def test_degenerate_boxes_rejected(self):
        with self.assertRaisesRegex(ValueError, "正面积"):
            fuse_preserving([], [_detection([0, 0, 0, 3], 0.9)], iou_threshold=0.5, max_det=4)
        with self.assertRaisesRegex(ValueError, "非负"):
            fuse_preserving([_detection([-1, 0, 2, 3], 0.9)], [], iou_threshold=0.5, max_det=4)


if __name__ == "__main__":
    unittest.main()
