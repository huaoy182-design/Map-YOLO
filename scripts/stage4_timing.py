"""在 GPU 空闲时统一实测端到端时延、显存峰值与 FLOPs。

口径与第三阶段一致：单图、读图前同步 GPU、检测结果回到主机后停止；30 张固定种子抽取的官方验证图，
重复 2 轮且第二轮逆序；预热 3 张。FLOPs 用 torch FlopCounter 在 1360×765 原图对应的实际网络输入上统计。
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, ROOT, gflops, image_path, input_shape, load_split, read_json, save_json, sha256, stamp, time_detector  # noqa: E402,E501
from map_yolo.stage1 import Stage1Detector  # noqa: E402


def main(a):
    import torch
    from map_yolo.environment import collect_environment

    jobs = read_json(a.jobs)
    gt = load_split("official_val")
    files = [image_path(gt, im) for im in random.Random(42).sample(gt["images"], a.images)]
    out_path = Path(a.output) if a.output else OUT / "timing" / f"{Path(a.jobs).stem}-{stamp()}.json"
    save_json(out_path.with_name(f"{out_path.stem}-environment.json"), collect_environment())
    results = {}
    for job in jobs:
        # 上一个模型的 CUDA 缓存会抬高下一组的 reserved 峰值，换组前释放闲置缓存。
        torch.cuda.empty_cache()
        w = ROOT / job["weights"]
        det = Stage1Detector(w, job["imgsz"], e2e=job.get("mode") == "e2e", half=job.get("half", False))
        kw = dict(mode=job.get("mode", "nms"), conf=job.get("conf", 0.25), iou=job.get("iou", 0.7),
                  max_det=job.get("max_det", 1000))
        if kw["mode"] == "soft":
            kw["sigma"] = job.get("sigma", 0.5)
        summary, rows = time_detector(det, files, repeats=2, warmup=3, interface=job.get("interface"), **kw)
        shape = input_shape(det, 1360, 765)
        summary.update(gflops_1360x765=gflops(det, shape), input_shape_1360x765=list(shape),
                       params=sum(p.numel() for p in det.model.parameters()), weights_sha256=sha256(w), **kw)
        results[job["tag"]] = dict(job=job, summary=summary, rows=rows)
        print(job["tag"], {k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()
                           if k.endswith("ms") or k.startswith(("gflops", "peak"))}, flush=True)
        save_json(out_path, results)
        del det
    print(out_path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("jobs")
    p.add_argument("--images", type=int, default=30)
    p.add_argument("--output")
    main(p.parse_args())
