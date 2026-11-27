"""将中间结果和检测框保存为 PNG，供人工检查坐标与候选区域。"""

import cv2
import numpy as np


def save_png(path, image):
    """编码后用 NumPy 写文件，支持 Windows 的中文路径。"""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"图像编码失败：{path}")
    encoded.tofile(path)


def residual_heatmap(residual):
    """统一使用 0 到 255 的色带，避免单张图归一化夸大微弱变化。"""
    return cv2.applyColorMap(np.clip(np.rint(residual), 0, 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def overlay_boxes(image, boxes, labels=()):
    """只绘制在副本上。矩形坐标的右下边界为半开区间。"""
    canvas = image.copy()
    h, w = canvas.shape[:2]
    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(w - 1, int(np.ceil(x2)) - 1), min(h - 1, int(np.ceil(y2)) - 1)
        cv2.rectangle(canvas, (left, top), (right, bottom), (0, 220, 255), 2)
        if labels:
            cv2.putText(canvas, labels[index], (left, max(top - 4, 14)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def detection_image(image, predictions):
    """带框图使用模型类别编号和置信度，坐标保留在 JSONL。"""
    return overlay_boxes(image, [d["xyxy"] for d in predictions],
                         [f'#{d["class_id"]} {d["confidence"]:.2f}' for d in predictions])
