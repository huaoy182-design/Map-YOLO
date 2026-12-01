"""任务 A：同一权重、不同输入分辨率的全图检测。保存低阈值原始预测、实测时延、显存与 FLOPs。

精度统计离线进行（stage4_evaluate.py）。预测只使用图像像素。
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import (OUT, STAGE3_WEIGHTS, gflops, image_path, input_shape, load_split,  # noqa: E402
                           predict_split, save_json, save_preds, sha256, stamp, time_detector)
from map_yolo.stage1 import Stage1Detector  # noqa: E402

RESOLUTIONS = (256, 320, 416, 512, 640, 960, 1280)
SPLITS = ("development", "parameters", "official_val")


def main(a):
    run = Path(a.run) if a.run else OUT / "resolution" / f"{a.tag}-{stamp()}"
    run.mkdir(parents=True, exist_ok=True)
    weights = Path(a.weights)
    cfg = dict(weights=str(weights), weights_sha256=sha256(weights), resolutions=a.resolutions, splits=a.splits,
               mode=a.mode, conf=a.conf, iou=a.iou, max_det=a.max_det, timing_images=a.timing_images,
               timing_split="official_val", timing_repeats=2, seed=42, half=a.half)
    if (run / "config.json").exists():  # 续跑：保留首次配置，只核对权重一致
        first = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if first["weights_sha256"] != cfg["weights_sha256"]:
            raise ValueError("续跑权重与运行目录不一致")
    else:
        save_json(run / "config.json", cfg)
    timing_gt = load_split("official_val")
    rng = random.Random(42)
    files = [image_path(timing_gt, im) for im in rng.sample(timing_gt["images"], a.timing_images)]
    perf = {}
    for R in a.resolutions:
        det = Stage1Detector(weights, R, half=a.half, e2e=a.mode == "e2e")
        for split in a.splits:
            path = run / f"{split}-{R}.pkl.gz"
            if path.exists():
                continue
            gt = load_split(split)
            preds = predict_split(det, gt, mode=a.mode, conf=a.conf, iou=a.iou, max_det=a.max_det)
            save_preds(path, preds)
            print(f"{R} {split} {sum(len(v) for v in preds.values())} boxes", flush=True)
        if a.no_timing:
            continue
        summary, rows = time_detector(det, files, mode=a.mode, conf=a.conf if a.timing_conf is None else a.timing_conf,
                                      iou=a.iou, max_det=a.max_det)
        shape = input_shape(det, 1360, 765)
        summary.update(gflops_1360x765=gflops(det, shape), input_shape_1360x765=list(shape),
                       gflops_square=gflops(det, (R, R)))
        perf[R] = dict(summary=summary, rows=rows)
        print(R, {k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()}, flush=True)
        save_json(run / "timing.json", perf)
    print(run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", default=str(STAGE3_WEIGHTS))
    p.add_argument("--tag", default="stage3w")
    p.add_argument("--run")
    p.add_argument("--resolutions", type=int, nargs="+", default=list(RESOLUTIONS))
    p.add_argument("--splits", nargs="+", default=list(SPLITS))
    p.add_argument("--mode", default="nms")
    p.add_argument("--conf", type=float, default=0.001)
    p.add_argument("--timing-conf", type=float, default=0.25, help="实测时延用工作点阈值（低阈值会放大 NMS 耗时）")
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--max-det", type=int, default=1000)
    p.add_argument("--timing-images", type=int, default=30)
    p.add_argument("--half", action="store_true")
    p.add_argument("--no-timing", action="store_true", help="只产生精度预测；时延在 GPU 空闲时单独测")
    main(p.parse_args())
