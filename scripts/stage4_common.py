"""第四阶段脚本共用：拆分读取、批量预测落盘、实测计时和 FLOPs。"""

from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import statistics
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

DATA = ROOT / "runs/stage3/data/visdrone"
STAGE3_WEIGHTS = ROOT / "runs/stage3/training/20261127-112012-937441/weights/last.pt"
OUT = ROOT / "runs/stage4"


def stamp():
    return datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_split(name):
    path = DATA / f"{name}.json" if name != "train_pool" else OUT / "data/train_pool.json"
    gt = json.loads(path.read_text(encoding="utf-8"))
    return gt


def image_path(gt, image):
    return Path(gt["image_root"]) / image["file_name"]


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_preds(path, preds):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 中途退出只能留下临时文件。下次只读取完整落盘的预测缓存。
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary_path = Path(temp.name)
    try:
        with gzip.open(temporary_path, "wb") as f:
            pickle.dump({int(k): v.astype(np.float32) for k, v in preds.items()}, f)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def load_preds(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def imread(path):
    """支持中文路径的读图（与 Ultralytics 对 cv2.imread 的补丁相同：np.fromfile + imdecode）。"""
    import cv2
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def predict_split(detector, gt, *, transform=None, **kwargs):
    """对拆分中每张图推理。transform(image, image_record) 可施加环境扰动（只用像素和固定种子）。"""
    import cv2

    preds = {}
    for image in gt["images"]:
        img = imread(image_path(gt, image))
        if transform is not None:
            img = transform(img, image)
        preds[image["id"]] = detector.detect(img, **kwargs)
    return preds


def time_detector(detector, files, *, repeats=2, warmup=3, interface=None, **kwargs):
    """端到端实测：读图前同步，检测结果回到主机后停止。与第三阶段相同的同步口径。"""
    import torch
    from map_yolo.stage1_interface import build_output

    dev = detector.device
    for f in files[:warmup]:
        img = imread(f)
        preds = detector.detect(img, **kwargs)
        if interface is not None:
            build_output(preds, img.shape, detector.imgsz, image=img, encode=True, **interface)
    torch.cuda.synchronize(dev)
    torch.cuda.reset_peak_memory_stats(dev)
    rows = []
    for r in range(repeats):
        for f in (files if r % 2 == 0 else files[::-1]):
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            img = imread(f)
            parts = {}
            preds = detector.detect(img, timing=parts, **kwargs)
            if interface is not None:
                interface_start = time.perf_counter()
                build_output(preds, img.shape, detector.imgsz, image=img, encode=True, **interface)
                parts["interface_ms"] = (time.perf_counter() - interface_start) * 1e3
            torch.cuda.synchronize(dev)
            t1 = time.perf_counter()
            rows.append(dict(file=Path(f).name, repeat=r, e2e_ms=(t1 - t0) * 1e3, **parts))
    peak = torch.cuda.max_memory_allocated(dev) / 2**20
    reserved = torch.cuda.max_memory_reserved(dev) / 2**20
    e2e = [x["e2e_ms"] for x in rows]
    summary = dict(n=len(rows), e2e_median_ms=statistics.median(e2e), e2e_mean_ms=statistics.fmean(e2e),
                   e2e_p90_ms=float(np.percentile(e2e, 90)),
                   model_median_ms=statistics.median(x["model_ms"] for x in rows),
                   preprocess_median_ms=statistics.median(x["preprocess_ms"] for x in rows),
                   postprocess_median_ms=statistics.median(x["postprocess_ms"] for x in rows),
                   peak_allocated_mib=peak, peak_reserved_mib=reserved)
    return summary, rows


def gflops(detector, shape_hw):
    """在指定网络输入尺寸上用 torch FlopCounter 统计一次前向的 GFLOPs（乘加记 2 FLOPs）。"""
    import torch
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.zeros(1, 3, *shape_hw, device=detector.device,
                    dtype=torch.float16 if detector.half else torch.float32)
    with torch.inference_mode(), FlopCounterMode(display=False) as counter:
        detector.model(x)
    return counter.get_total_flops() / 1e9


def input_shape(detector, w, h):
    import numpy as np
    img = np.zeros((h, w, 3), dtype=np.uint8)
    return detector.prepare(img).input_shape
