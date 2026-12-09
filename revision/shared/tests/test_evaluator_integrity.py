"""Minimal evaluator & fusion boundary unit tests required by Section 2.4 & 4.3."""

from __future__ import annotations

import numpy as np
import pytest

from benchmark_dota_cross_dataset import TINY_AREA, evaluate_vehicles
from map_yolo.ctcf_fusion import FusionConfig, fuse_ctcf
from map_yolo.dual_branch import fuse_preserving
from map_yolo.evaluation import evaluate_method
from map_yolo.visdrone import effective_scales
from map_yolo.visdrone_metrics import prepare_visdrone_evaluation
from run_multires_detection import evaluate as eval_multires


def _gt(images, annotations, ignored_regions=(), ignored_annotations=(), other_annotations=()):
    return {
        "images": images,
        "categories": [{"id": i, "name": f"c{i}"} for i in range(1, 11)],
        "annotations": list(annotations),
        "ignored_regions": list(ignored_regions),
        "ignored_annotations": list(ignored_annotations),
        "other_annotations": list(other_annotations),
    }


def test_class_mapping_and_out_of_scope():
    gt = _gt(
        [{"id": 1, "width": 640, "height": 480}],
        [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400}],
    )
    preds = {
        1: [
            {"class_id": 0, "confidence": 0.9, "xyxy": [10, 10, 30, 30]},
            {"class_id": 99, "confidence": 0.8, "xyxy": [100, 100, 120, 120]},
        ]
    }
    res = evaluate_method(gt, preds, preds, iou_threshold=0.5, max_detections=500, category_id_map={0: 1})
    assert res["true_positives"] == 1
    assert res["false_positives"] == 0
    assert res["out_of_scope_predictions_count"] == 1


def test_ignore_regions_do_not_penalize_fp():
    gt = _gt(
        [{"id": 1, "width": 640, "height": 480}],
        [{"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "raw_bbox": [10, 10, 20, 20], "area": 400}],
        ignored_regions=[{"id": 20, "image_id": 1, "category_id": 0, "bbox": [100, 100, 60, 60], "raw_bbox": [100, 100, 60, 60], "area": 3600}],
    )
    preds = {
        1: [
            {"class_id": 0, "confidence": 0.9, "xyxy": [10, 10, 30, 30]},
            # Completely inside ignored_region -> should be ignored, NOT FP
            {"class_id": 0, "confidence": 0.85, "xyxy": [110, 110, 140, 140]},
        ]
    }
    clean_gt, mapped, audit = prepare_visdrone_evaluation(
        gt, {"m": preds}, category_id_map={i: i + 1 for i in range(10)}
    )
    assert audit["methods"]["m"]["excluded_region_predictions"] == 1
    res = evaluate_method(clean_gt, mapped["m"], mapped["m"], iou_threshold=0.5, max_detections=500)
    assert res["true_positives"] == 1
    assert res["false_positives"] == 0


def test_500_detection_cap_respected():
    gt = _gt(
        [{"id": 1, "width": 1000, "height": 1000}],
        [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [900, 900, 20, 20], "area": 400}],
    )
    # 500 higher-scoring FPs + 1 lower-scoring TP at rank 501
    preds = {
        1: [
            {"class_id": 0, "confidence": 0.9 - i * 1e-4, "xyxy": [10 + (i % 40) * 10, 10 + (i // 40) * 10, 18 + (i % 40) * 10, 18 + (i // 40) * 10]}
            for i in range(500)
        ]
        + [{"class_id": 0, "confidence": 0.1, "xyxy": [900, 900, 920, 920]}]
    }
    res = evaluate_method(gt, {1: []}, preds, iou_threshold=0.5, max_detections=500, category_id_map={0: 1})
    assert res["ap50"] == pytest.approx(0.0)


def test_tiny_boundary_visdrone_640_ref_vs_dota_native():
    # VisDrone: 1280x720 -> effective scale at 640 ref is 0.5 in x and y.
    # A 23x23 native box -> 11.5x11.5 at 640 ref -> area 132.25 < 144 -> TINY.
    # A 24x24 native box -> 12x12 at 640 ref -> area 144 -> NOT tiny (< 12px exclusive!).
    sx, sy = effective_scales(1280, 720, 640)
    assert sx == pytest.approx(0.5) and sy == pytest.approx(0.5)
    gt = _gt(
        [{"id": 1, "width": 1280, "height": 720}],
        [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 23, 23], "raw_bbox": [10, 10, 23, 23], "area": 529},
            {"id": 2, "image_id": 1, "category_id": 1, "bbox": [100, 100, 24, 24], "raw_bbox": [100, 100, 24, 24], "area": 576},
        ],
    )
    preds = {1: [{"class_id": 0, "confidence": 0.9, "xyxy": [10, 10, 33, 33]}]}
    cfg = {"low_size": 640, "tiny_px": 12, "match_conf": 0.25, "match_iou": 0.5, "max_det": 500}
    res = eval_multires(gt, preds, cfg)
    assert res["tiny"]["ground_truth_count"] == 1
    assert res["tiny"]["true_positives"] == 1

    # DOTA: native HBB area <= 32^2 = 1024 (inclusive!)
    dota_gt = [np.array([[0, 0, 32, 32], [100, 100, 133, 132]], dtype=np.float64)]  # 1024 (tiny) & 1056 (non-tiny)
    dota_preds = [[{"xyxy": [0, 0, 32, 32], "confidence": 0.9, "class_id": 0}]]
    dota_res = evaluate_vehicles(dota_preds, dota_gt)
    assert TINY_AREA == 1024.0
    assert dota_res["tiny_gt_count"] == 1
    assert dota_res["tiny_recall"] == pytest.approx(1.0)


def test_empty_image_duplicate_boxes_and_tied_scores():
    gt = _gt(
        [{"id": 1, "width": 640, "height": 480}, {"id": 2, "width": 640, "height": 480}],
        [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20], "area": 400}],
    )
    # Image 1 has duplicate identical boxes with tied scores -> 1 TP, 1 FP; Image 2 is empty with 1 FP
    preds = {
        1: [
            {"class_id": 0, "confidence": 0.8, "xyxy": [10, 10, 30, 30]},
            {"class_id": 0, "confidence": 0.8, "xyxy": [10, 10, 30, 30]},
        ],
        2: [{"class_id": 0, "confidence": 0.7, "xyxy": [50, 50, 80, 80]}],
    }
    res = evaluate_method(gt, preds, preds, iou_threshold=0.5, max_detections=500, category_id_map={0: 1})
    assert res["true_positives"] == 1
    assert res["false_positives"] == 2
    assert res["recall"] == pytest.approx(1.0)


def test_ctcf_confirm_edge_cases_tied_scores_competition_and_top500():
    # 1. Tied-score cross-box competition: two nearby working Scout boxes with identical score 0.6.
    # Confirm with protect_match_order=True must cap the later box's upgrade below the earlier competitor's score.
    base = [
        {"class_id": 0, "confidence": 0.60, "xyxy": [100.0, 100.0, 120.0, 120.0]},
        {"class_id": 0, "confidence": 0.60, "xyxy": [108.0, 100.0, 128.0, 120.0]},
    ]
    local = [[{"class_id": 0, "confidence": 0.95, "xyxy": [108.0, 100.0, 128.0, 120.0]}]]
    cfg = FusionConfig(eta=1.0, confirm_protected=True, protect_match_order=True, max_det=500)
    out = fuse_ctcf(base, local, [(80, 80, 200, 200)], (640, 640), budget=1, config=cfg)
    assert out[0]["xyxy"] == [100.0, 100.0, 120.0, 120.0]
    assert out[1]["confidence"] <= 0.60

    # 2. Legacy fuse_preserving ghost suppression: a low-conf base box (0.05) blocks a high-conf crop box (0.90)
    # because fuse_preserving inserts all base boxes first regardless of confidence!
    base_ghost = [{"class_id": 0, "confidence": 0.05, "xyxy": [10.0, 10.0, 30.0, 30.0]}]
    crop_high = [{"class_id": 0, "confidence": 0.90, "xyxy": [10.0, 10.0, 30.0, 30.0]}]
    legacy = fuse_preserving(base_ghost, crop_high, iou_threshold=0.5, max_det=500)
    assert len(legacy) == 1 and legacy[0]["confidence"] == pytest.approx(0.05)

    # 3. Top-500 truncation: 500 base boxes with 499 low-conf + 1 working box; adding high-conf crop can push out lowest base
    base_500 = [{"class_id": 0, "confidence": 0.80, "xyxy": [0.0, 0.0, 10.0, 10.0]}] + [
        {"class_id": 0, "confidence": 0.01 + i * 1e-5, "xyxy": [50.0 + (i % 20) * 20, 50.0 + (i // 20) * 20, 60.0 + (i % 20) * 20, 60.0 + (i // 20) * 20]}
        for i in range(499)
    ]
    crop_new = [[{"class_id": 0, "confidence": 0.75, "xyxy": [500.0, 500.0, 520.0, 520.0]}]]
    out_500 = fuse_ctcf(base_500, crop_new, [(480, 480, 600, 600)], (640, 640), budget=1, config=cfg)
    assert len(out_500) == 500
    assert out_500[0]["confidence"] == pytest.approx(0.80)
    assert out_500[1]["confidence"] == pytest.approx(0.75)
