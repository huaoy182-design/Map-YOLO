"""第四阶段召回优先评价：逐真值记录匹配置信度，离线得到任意阈值下的召回、漏检与假阳性。

真值只用于离线评价。忽略区处理复用第三阶段的 VisDrone 官方规则（prepare_visdrone_evaluation）：
0 类区域覆盖至少 50% 的真值与预测一并排除；score=0 的同类框作为 crowd，吸收匹配到它的预测。

匹配按 COCO 规则：预测按分数降序，各自选择 IoU≥阈值、尚未匹配且 IoU 最大的真值；
未匹配到正常真值但与 crowd 的 IoU（交/预测面积）≥阈值时忽略。贪心按分数顺序进行，
所以阈值 t 下的匹配等于全量匹配中分数≥t 的前缀，每个真值只需保存其匹配预测的分数。

两种匹配：``cls``（同类）与 ``any``（类别无关前景覆盖）。
"""

from __future__ import annotations

from math import sqrt

import numpy as np

from .visdrone import effective_scales
from .visdrone_metrics import prepare_visdrone_evaluation

IDENTITY_MAP = {i: i + 1 for i in range(10)}
REPORT_EDGES = (0, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)


def _iou_matrix(a, b):
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (aa[:, None] + ab[None, :] - inter), inter / np.maximum(aa[:, None], 1e-9)


def _greedy(pred_boxes, pred_cls, gt_boxes, gt_cls, crowd_boxes, crowd_cls, thr, class_aware):
    """返回 (每个真值匹配的预测序号或 -1, 每个预测状态：1 TP、0 FP、-1 忽略)。预测已按分数降序。"""
    n, g = len(pred_boxes), len(gt_boxes)
    gt_match = np.full(g, -1, dtype=np.int64)
    state = np.zeros(n, dtype=np.int8)
    if n == 0:
        return gt_match, state
    iou, _ = _iou_matrix(pred_boxes, gt_boxes) if g else (np.zeros((n, 0)), None)
    if class_aware and g:
        iou = np.where(pred_cls[:, None] == gt_cls[None, :], iou, 0.0)
    if len(crowd_boxes):
        _, ioa = _iou_matrix(pred_boxes, crowd_boxes)
        if class_aware:
            ioa = np.where(pred_cls[:, None] == crowd_cls[None, :], ioa, 0.0)
        crowd_hit = (ioa >= thr).any(1)
    else:
        crowd_hit = np.zeros(n, dtype=bool)
    taken = np.zeros(g, dtype=bool)
    for i in range(n):
        if g:
            row = np.where(taken, -1.0, iou[i])
            j = int(row.argmax())
            if row[j] >= thr:
                taken[j] = True
                gt_match[j] = i
                state[i] = 1
                continue
        state[i] = -1 if crowd_hit[i] else 0
    return gt_match, state


def match_split(ground_truth, predictions, *, iou=0.5, ref_size=640, input_size=None, category_map=None):
    """predictions: {image_id: ndarray (N,6) x1,y1,x2,y2,score,model_class}。

    返回 (objects, images)：objects 为逐真值记录；images 为逐图预测状态（用于 FP 统计）。
    """
    mapping = category_map or IDENTITY_MAP
    as_dicts = {img: [dict(xyxy=[float(v) for v in row[:4]], class_id=int(row[5]), confidence=float(row[4]))
                      for row in arr] for img, arr in predictions.items()}
    coco, kept, _ = prepare_visdrone_evaluation(ground_truth, {"m": as_dicts}, category_id_map=mapping)
    kept = kept["m"]
    sizes = {im["id"]: (im["width"], im["height"]) for im in coco["images"]}
    by_image = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)
    objects, images = [], {}
    for image_id, (w, h) in sizes.items():
        anns = by_image.get(image_id, [])
        normal = [a for a in anns if not a["iscrowd"]]
        crowd = [a for a in anns if a["iscrowd"]]
        to_xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]  # noqa: E731
        gt_boxes = np.array([to_xyxy(a["bbox"]) for a in normal], dtype=float).reshape(-1, 4)
        gt_cls = np.array([a["category_id"] for a in normal], dtype=int)
        cr_boxes = np.array([to_xyxy(a["bbox"]) for a in crowd], dtype=float).reshape(-1, 4)
        cr_cls = np.array([a["category_id"] for a in crowd], dtype=int)
        dets = sorted(kept.get(image_id, []), key=lambda d: -d["confidence"])
        pb = np.array([d["xyxy"] for d in dets], dtype=float).reshape(-1, 4)
        pc = np.array([d["class_id"] for d in dets], dtype=int)
        ps = np.array([d["confidence"] for d in dets], dtype=float)
        m_cls, st_cls = _greedy(pb, pc, gt_boxes, gt_cls, cr_boxes, cr_cls, iou, True)
        m_any, st_any = _greedy(pb, pc, gt_boxes, gt_cls, cr_boxes, cr_cls, iou, False)
        best_any = _iou_matrix(gt_boxes, pb)[0].max(1) if len(pb) and len(gt_boxes) else np.zeros(len(gt_boxes))
        images[image_id] = dict(scores=ps, state_cls=st_cls, state_any=st_any, classes=pc, boxes=pb)
        sx, sy = effective_scales(w, h, ref_size)
        if input_size:
            ix, iy = effective_scales(w, h, input_size)
        for k, a in enumerate(normal):
            bw, bh = a["bbox"][2], a["bbox"][3]
            row = dict(annotation_id=a["id"], image_id=image_id, category_id=a["category_id"],
                       width=bw, height=bh, original_side=sqrt(bw * bh), ref_side=sqrt(bw * sx * bh * sy),
                       occlusion=a.get("occlusion"), truncation=a.get("truncation"),
                       conf_cls=float(ps[m_cls[k]]) if m_cls[k] >= 0 else None,
                       conf_any=float(ps[m_any[k]]) if m_any[k] >= 0 else None,
                       best_iou_any=float(best_any[k]) if len(best_any) else 0.0)
            if input_size:
                row["input_side"] = sqrt(bw * ix * bh * iy)
            objects.append(row)
    return objects, images


def recall_at(objects, conf, *, lo=0.0, hi=float("inf"), key="ref_side", mode="any", where=None):
    rows = [o for o in objects if lo <= o[key] < hi and (where is None or where(o))]
    hit = sum(1 for o in rows if o[f"conf_{mode}"] is not None and o[f"conf_{mode}"] >= conf)
    return dict(gt=len(rows), hit=hit, miss=len(rows) - hit, recall=hit / len(rows) if rows else None)


def false_positives(images, conf, mode="any"):
    fp = tp = 0
    for v in images.values():
        sel = v["scores"] >= conf
        fp += int(np.count_nonzero(v[f"state_{mode}"][sel] == 0))
        tp += int(np.count_nonzero(v[f"state_{mode}"][sel] == 1))
    n = max(len(images), 1)
    return dict(fp=fp, tp=tp, fp_per_image=fp / n, precision=tp / (tp + fp) if tp + fp else None)


def size_table(objects, conf, edges=REPORT_EDGES, key="ref_side"):
    out = []
    for lo, hi in zip(edges, (*edges[1:], float("inf"))):
        a = recall_at(objects, conf, lo=lo, hi=hi, key=key, mode="any")
        c = recall_at(objects, conf, lo=lo, hi=hi, key=key, mode="cls")
        out.append(dict(lo=lo, hi=hi, gt=a["gt"], recall_any=a["recall"], miss_any=a["miss"],
                        recall_cls=c["recall"], miss_cls=c["miss"]))
    return out


def coco_ap(ground_truth, predictions, *, max_det=500, category_map=None):
    """整体 mAP50 与 mAP50:95（pycocotools 101 点，忽略区与 crowd 规则与第三阶段一致）。"""
    from contextlib import redirect_stdout
    from io import StringIO

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    mapping = category_map or IDENTITY_MAP
    as_dicts = {img: [dict(xyxy=[float(v) for v in row[:4]], class_id=int(row[5]), confidence=float(row[4]))
                      for row in arr] for img, arr in predictions.items()}
    coco, kept, _ = prepare_visdrone_evaluation(ground_truth, {"m": as_dicts}, category_id_map=mapping)
    labels = COCO()
    labels.dataset = coco
    with redirect_stdout(StringIO()):
        labels.createIndex()
    rows = []
    for image_id, dets in kept["m"].items():
        dets = sorted(dets, key=lambda d: -d["confidence"])[:max_det]
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            rows.append(dict(image_id=image_id, category_id=d["class_id"], bbox=[x1, y1, x2 - x1, y2 - y1],
                             score=d["confidence"]))
    if not rows:
        return dict(ap50=0.0, ap50_95=0.0)
    with redirect_stdout(StringIO()):
        dt = labels.loadRes(rows)
        ev = COCOeval(labels, dt, "bbox")
        ev.params.maxDets = [max_det]
        ev.params.areaRng = [[0, 1e10]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
        ev.accumulate()
    p = ev.eval["precision"][:, :, :, 0, 0]

    def mean(v):
        v = v[v >= 0]
        return float(v.mean()) if v.size else None

    return dict(ap50=mean(p[0]), ap50_95=mean(p))
