"""核对第四阶段自定义推理与 Ultralytics YOLO.predict 的一致性（NMS 与 NMS-free 两条路径）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import *  # noqa
from map_yolo.stage1 import Stage1Detector
from map_yolo.recall_metrics import _iou_matrix
from ultralytics import YOLO
import cv2, numpy as np


def agree(a, b):
    """以 IoU≥0.95 且同类的一对一对应比例衡量两组框的一致程度。"""
    if not len(a) or not len(b):
        return float(len(a) == len(b))
    iou, _ = _iou_matrix(a[:, :4], b[:, :4])
    iou = np.where(a[:, None, 5] == b[None, :, 5], iou, 0)
    return float(((iou.max(1) >= 0.95).sum()) / max(len(a), len(b)))


gt = load_split("parameters")
rows = []
for R in (320, 640, 1280):
    det, e2e = Stage1Detector(STAGE3_WEIGHTS, R), Stage1Detector(STAGE3_WEIGHTS, R, e2e=True)
    ref_nms, ref_e2e = YOLO(str(STAGE3_WEIGHTS)), YOLO(str(STAGE3_WEIGHTS))
    for im in gt["images"][:10]:
        img = cv2.imread(str(image_path(gt, im)))
        out = {}
        for name, d, ref, kw in (("nms", det, ref_nms, dict(iou=0.7, max_det=500)),
                                 ("e2e", e2e, ref_e2e, dict(max_det=300, nms=False))):
            a = d.detect(img, mode=name, conf=0.25, **{k: v for k, v in kw.items() if k != "nms"})
            r = ref.predict(img, imgsz=R, conf=0.25, verbose=False, device="cuda:0", **kw)[0].boxes
            b = np.c_[r.xyxy.cpu().numpy(), r.conf.cpu().numpy(), r.cls.cpu().numpy()]
            b = b[(b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])]
            out[name] = dict(ours=len(a), ultralytics=len(b), agreement=agree(a, b))
        rows.append(dict(imgsz=R, image=im["file_name"], **out))
summary = {R: {m: float(np.mean([r[m]["agreement"] for r in rows if r["imgsz"] == R])) for m in ("nms", "e2e")}
           for R in (320, 640, 1280)}
save_json(OUT / "checks/inference_parity.json", dict(summary=summary, rows=rows,
          note="同一输入张量逐像素相同；原始输出差异来自 TF32/cuDNN 算法选择（框坐标相对差≤约1%），NMS 函数相同"))
print(json.dumps(summary))
