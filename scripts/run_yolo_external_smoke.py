"""用独立类别头验证外部数据集可以实际训练，保留独立评价。"""

import gc
from json import JSONDecodeError
import time

import torch
from ultralytics import YOLO

from stage4_common import ROOT, read_json, save_json, sha256


OUT = ROOT / "runs/opencode-yolo-expansion-20261204"
DATA = ROOT / "data/expansion"


def wait_for_screen():
    """筛查占用同一块 GPU 时先等待，避免显存和耗时互相影响。"""
    progress = OUT / "screen/screen-summary.json"
    config = read_json(ROOT / "configs/yolo_frontier_screen.json")
    deadline = time.monotonic() + 420
    while time.monotonic() < deadline:
        if progress.is_file():
            try:
                if set(read_json(progress)["arms"]) == set(config["arms"]):
                    return
            except JSONDecodeError:
                pass  # 首轮正在刷新结果时等下一次读取。
        time.sleep(5)
    raise TimeoutError("先前的单 GPU 筛查未在等待时限内结束")


def train(job, dataset, weights, epochs):
    folder = OUT / "external" / job
    metadata = folder / "smoke.json"
    if metadata.exists():
        return read_json(metadata)
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    model = YOLO(weights)
    metrics = model.train(data=str(DATA / dataset / "dataset.yaml"), imgsz=512, epochs=epochs,
                          batch=4, workers=0, device=0, seed=142, deterministic=True, amp=True,
                          cache=False, plots=False, mosaic=0., project=str(folder.parent), name=job,
                          optimizer="AdamW", lr0=.001)
    torch.cuda.synchronize()
    checkpoint = folder / "weights/last.pt"
    summary = dict(dataset=dataset, initial_checkpoint=weights, epochs=epochs,
                   wall_seconds=time.perf_counter() - start, dataset_audit=sha256(DATA / dataset / "import.json"),
                   checkpoint_sha256=sha256(checkpoint), peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                   validation={key: float(value) for key, value in metrics.results_dict.items()})
    save_json(metadata, summary)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"EXTERNAL_DONE {job}", flush=True)
    return summary


if __name__ == "__main__":
    wait_for_screen()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    jobs = [("dota8-coco", "dota8", "weights/yolo26n.pt", 1)]
    if (DATA / "vedai_rgb_subset/dataset.yaml").exists():
        jobs += [("vedai-coco", "vedai_rgb_subset", "weights/yolo26n.pt", 2),
                 ("vedai-visdrone", "vedai_rgb_subset", "runs/stage4/training/T0_640/weights/last.pt", 2)]
    results = {}
    for job, dataset, weights, epochs in jobs:
        results[job] = train(job, dataset, weights, epochs)
        save_json(OUT / "external/external-summary.json", results)
