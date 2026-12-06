"""验证局部边界标签与保留强全图结果的工作点。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from run_yolo_crop_adaptation import score_curve, transformed_labels


def detection(x, score):
    return dict(xyxy=[x, 30, x + 8, 38], confidence=score, class_id=0)


def test_crop_labels_preserve_boundary_ignore():
    labels, positives, total = transformed_labels(
        "0 0.6 0.5 0.1 0.1\n1 0.33 0.5 0.2 0.2\n", (320, 640, 3), (240, 0, 560, 320)
    )
    assert [row.split()[0] for row in labels.splitlines()] == ["0", "10"]
    assert (positives, total) == (1, 2)


def test_curve_keeps_anchor_and_counts_new_false_positives():
    gt = dict(categories=[{"id": n} for n in range(1, 11)], images=[dict(id=1, width=640, height=640)],
              annotations=[dict(id=n, image_id=1, category_id=1, bbox=[x, 30, 8, 8], raw_bbox=[x, 30, 8, 8])
                           for n, x in ((1, 20), (2, 80))],
              ignored_regions=[], ignored_annotations=[], other_annotations=[])
    policy = dict(fuse_iou=.5, max_det=500, low_size=640, match_iou=.5, tiny_px=12)
    curve = score_curve(gt, {1: [detection(20, .26)]},
                        {1: [detection(20, .9), detection(80, .4), detection(150, .3)]}, policy, 0)
    rows = {r["crop_confidence"]: r for r in curve}
    assert rows[1.01]["recovered_tiny"] == 0
    assert rows[.4]["missed_tiny"] == 1
    assert rows[.4]["recovered_ids"] == [2]
    assert rows[.4]["added_fp_per_image"] == 0
    assert rows[.3]["added_fp_per_image"] == 1
