"""仅从图像清单运行 YOLO，真值、忽略区与尺度分析在离线进程中处理。"""

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch

from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json
from map_yolo.detectors import build_detector
from map_yolo.experiment import read_bgr


def image_paths(dataset, split):
    """只读取文件清单。标注 JSON 路径在检测进程中没有使用。"""
    record = dataset["splits"][split]
    image_root = Path(dataset["sources"][record["source"]]["image_root"])
    return [image_root / name for name in record["files"]]


@torch.inference_mode()
def run(cfg, out):
    dataset = read_json(ROOT / cfg["dataset"])
    gpu = torch.device(cfg["device"]) if cfg["device"].startswith("cuda") else None
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    options = dict(iou=cfg["iou"], max_det=cfg["max_det"], agnostic_nms=False)
    batches = []
    for size in cfg["imgsz"]:
        for label, conf in (("work", cfg["operating_conf"]), ("ap", cfg["ap_conf"])):
            detector = build_detector("full", ROOT / cfg["weights"], cfg["device"], size, conf,
                                      options=options, record_batch=batches.append)
            if list(detector.keywords["model"].names.values()) != [cat["name"] for cat in dataset["categories"]]:
                raise RuntimeError("冻结权重的类别顺序与 VisDrone 十类映射不同")
            for split in cfg["splits"]:
                images = image_paths(dataset, split)
                for _ in range(cfg["warmup"]):
                    batches.clear()
                    detector(read_bgr(images[0]))
                filename = out / f"{split}-{size}-{label}.jsonl"
                with filename.open("x", encoding="utf-8") as stream:
                    for image in images:
                        batches.clear()
                        if gpu is not None:
                            torch.cuda.synchronize(gpu)
                            torch.cuda.reset_peak_memory_stats(gpu)
                        start = time.perf_counter_ns()
                        frame = read_bgr(image)
                        predictions = detector(frame)
                        if gpu is not None:
                            torch.cuda.synchronize(gpu)
                        e2e = (time.perf_counter_ns() - start) / 1e6
                        if len(batches) != 1 or batches[0].device != cfg["device"]:
                            raise RuntimeError("设备或模型输入计数异常")
                        batch, = batches
                        allocated = torch.cuda.max_memory_allocated(gpu) / 2**20 if gpu is not None else None
                        row = dict(image=image.name, width=frame.shape[1], height=frame.shape[0],
                                   e2e_ms=e2e, inference_ms=batch.inference_ms,
                                   allocated_mib=allocated, detections=predictions)
                        stream.write(json.dumps(row, allow_nan=False) + "\n")
                print(f"{split} {size} {label} {len(images)} 张", flush=True)
            del detector


def launch(config_path):
    cfg = read_json(config_path)
    out = ROOT / cfg["output"] / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    save_json(out / "config.json", cfg)
    manifest = dict(status="running", weight_sha256=sha256(ROOT / cfg["weights"]),
                    dataset_sha256=sha256(ROOT / cfg["dataset"]))
    try:
        run(cfg, out)
        manifest["status"] = "completed"
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        save_json(out / "manifest.json", manifest)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage3_scale.json")
    print(f"预测输出 {launch(parser.parse_args().config)}")
