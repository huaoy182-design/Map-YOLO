"""同分辨率模型交替请求复测延迟，避免模型组顺序与设备状态混淆。"""

import random
import statistics
import time

import numpy as np
import torch

from stage4_common import ROOT, image_path, imread, load_split, read_json, save_json
from map_yolo.stage1 import Stage1Detector


RUN = ROOT / "runs/specialization"


def main():
    cfg = read_json(ROOT / "configs/scale_specialization.json")
    gt = load_split("official_val")
    files = [image_path(gt, im) for im in random.Random(cfg["seed"]).sample(gt["images"], 20)]
    file_order = {path: index for index, path in enumerate(files)}
    rows = read_json(RUN / "confirm-evaluation.json")
    output = {}
    dev = torch.device("cuda:0")
    for size in cfg["sizes"]:
        jobs = [r for r in rows if r["imgsz"] == size]
        models = {r["tag"]: Stage1Detector(RUN / "training/confirm" / r["tag"] / "weights/last.pt", size) for r in jobs}
        for item in jobs:
            for f in files[:3]:
                models[item["tag"]].detect(imread(f), conf=item["parameter"]["conf"], max_det=500)
        measured = {r["tag"]: [] for r in jobs}
        for rep in range(2):
            for f in files if rep == 0 else reversed(files):
                offset = (file_order[f] + rep) % len(jobs)
                for r in jobs[offset:] + jobs[:offset]:
                    torch.cuda.synchronize(dev)
                    t0 = time.perf_counter()
                    stages = {}
                    models[r["tag"]].detect(imread(f), conf=r["parameter"]["conf"], max_det=500, timing=stages)
                    torch.cuda.synchronize(dev)
                    measured[r["tag"]].append(dict(image=f.name, repeat=rep, order_offset=offset, **stages,
                                                   e2e_ms=(time.perf_counter() - t0) * 1000))
        for tag, samples in measured.items():
            times = [r["e2e_ms"] for r in samples]
            output[tag] = dict(samples=samples, median_ms=statistics.median(times),
                               p90_ms=float(np.percentile(times, 90)),
                               model_median_ms=statistics.median(r["model_ms"] for r in samples))
        del models
    save_json(RUN / "paired-timing.json", output)


if __name__ == "__main__":
    main()
