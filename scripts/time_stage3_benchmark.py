"""用固定图像子集复测第三阶段各方法的单图端到端耗时，不读取评价真值。"""

import argparse
import gc
import hashlib
import json
import math
import random
import statistics
from pathlib import Path

from run_experiment import ROOT, save_json, sha256


METHODS = ("A", "B", "C", "D7", "D19", "D42", "E", "F", "G", "EN")
STAGE_TIMES = ("e2e_ms", "inference_ms", "background_ms", "residual_ms",
               "threshold_ms", "resize_ms", "select_ms", "fusion_ms")


def sample_images(manifest, split, count, seed):
    """排序后无放回采样，输入列表顺序不会改变计时图像。"""
    metadata = manifest["splits"][split]
    files = sorted(metadata["files"])
    if len(files) != len(set(files)):
        raise ValueError(f"拆分包含重名图像：{split}")
    if type(count) is not int or not 1 <= count <= len(files):
        raise ValueError(f"计时子集数量须在 1–{len(files)} 内：{split}")
    root = Path(manifest["sources"][metadata["source"]]["image_root"])
    split_seed = int.from_bytes(hashlib.sha256(split.encode()).digest()[:8], "big") ^ seed
    return [root / filename for filename in sorted(random.Random(split_seed).sample(files, count))]


def timing_schedule(images, methods, budgets, repeat, seed):
    """按方法分块只保留一个模型。相邻两轮反向方法顺序，块内重新洗牌。"""
    rng = random.Random(seed)
    order = list(methods)
    rng.shuffle(order)
    shift = (repeat // 2) % len(order)
    order = order[shift:] + order[:shift]
    if repeat % 2:
        order.reverse()
    for method in order:
        selected_budgets = [0] if method in ("A", "B") else [24] if method == "EN" else budgets
        requests = [(image, budget) for image in images for budget in selected_budgets]
        random.Random(f"{seed}/{repeat}/{method}").shuffle(requests)
        yield method, requests


def _percentile(values, fraction):
    """使用线性插值，在样本只有一项时也有定义。"""
    position = fraction * (len(values) - 1)
    left = math.floor(position)
    right = math.ceil(position)
    return values[left] + (position - left) * (values[right] - values[left])


def summary_rows(records):
    """每个方法/预算独立汇总，保留重复试验的数目和实际裁剪数。"""
    groups = {}
    for row in records:
        groups.setdefault((row["method"], row["budget"]), []).append(row)
    summary = []
    for (method, budget), rows in sorted(groups.items()):
        times = sorted(row["e2e_ms"] for row in rows)
        means = {key: statistics.mean(row[key] for row in rows) for key in STAGE_TIMES}
        peaks = {key: max((row[key] for row in rows if row[key] is not None), default=None)
                 for key in ("peak_allocated_mib", "peak_reserved_mib")}
        summary.append(dict(method=method, budget=budget, num_requests=len(rows),
                            num_images=len({row["image"] for row in rows}),
                            mean_e2e_ms=means["e2e_ms"], median_e2e_ms=statistics.median(times),
                            p90_e2e_ms=_percentile(times, 0.90), min_e2e_ms=times[0], max_e2e_ms=times[-1],
                            e2e_stdev_ms=statistics.stdev(times) if len(times) > 1 else None,
                            mean_stage_ms=means, **peaks,
                            mean_crops=statistics.mean(row["crop_count"] for row in rows),
                            mean_candidates=statistics.mean(row["candidate_count"] for row in rows),
                            mean_union_ratio=statistics.mean(row["union_ratio"] for row in rows),
                            mean_model_inputs=statistics.mean(row["model_inputs"] for row in rows)))
    return summary


def timing_row(result, *, split, method, budget, image, repeat, order):
    """保存每个同步后的请求，遗漏的关键计时字段立即报错。"""
    stage_times = {key: result[key] for key in STAGE_TIMES}
    if stage_times["e2e_ms"] <= 0 or any(not math.isfinite(value) or value < 0 for value in stage_times.values()):
        raise ValueError("计时须为有限的非负数，端到端耗时须为正")
    return dict(split=split, method=method, budget=budget, image=image.name,
                repeat=repeat + 1, order=order, **stage_times,
                peak_allocated_mib=result["peak_allocated_mib"], peak_reserved_mib=result["peak_reserved_mib"],
                model_inputs=result["model_inputs"], candidate_count=result["candidate_count"],
                union_ratio=result["union_ratio"], crop_count=len(result["crop_boxes"]),
                detection_count=len(result["detections"]))


def measure_split(out, manifest, profile, cfg, split, make_predictor, single_request):
    """逐个方法复测，预热从日志排除。复用正式实验请求实现。"""
    import torch

    settings = cfg["timing"]
    seed = settings["seed"]
    repeats = settings["repeats"]
    warmup = settings["warmup"]
    if type(repeats) is not int or repeats < 1 or type(warmup) is not int or warmup < 0:
        raise ValueError("重复数须为正整数，预热数须为非负整数")
    images = sample_images(manifest, split, settings["images_per_split"], seed)
    methods = cfg.get("methods", METHODS)
    budgets = cfg["budgets"]
    folder = out / split
    folder.mkdir(exist_ok=True, parents=True)
    records = []
    raw_path = folder / "timing.jsonl"
    state_path = folder / "timing_manifest.json"
    state = dict(status="running", split=split, image_paths=[str(path) for path in images],
                 seed=seed, warmup=warmup, repeats=repeats, methods=list(methods), budgets=budgets,
                 schedule="randomized method blocks; reverse every second repeat; shuffled image-budget requests")
    with raw_path.open("x", encoding="utf-8") as stream:
        save_json(state_path, state)
        try:
            for repeat in range(repeats):
                for method, requests in timing_schedule(images, methods, budgets, repeat, seed):
                    model = make_predictor(method, cfg, cfg["operating_conf"])
                    try:
                        # 最大实际预算预热裁剪路径，测试会保持一个方法、一个模型。
                        largest = max(budget for _, budget in requests)
                        for i in range(warmup):
                            single_request(images[i % len(images)], method, largest, model, cfg, profile)
                        for image, budget in requests:
                            result = single_request(image, method, budget, model, cfg, profile)
                            row = timing_row(result, split=split, method=method, budget=budget,
                                             image=image, repeat=repeat, order=len(records) + 1)
                            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                            records.append(row)
                        stream.flush()
                    finally:
                        del model
                        gc.collect()
                        if cfg["device"].startswith("cuda"):
                            # 只在方法块之间清理分配器，避免把清理耗时混入真实请求。
                            torch.cuda.empty_cache()
                    print(f"{split} 第 {repeat + 1}/{repeats} 轮 {method} 完成 {len(requests)} 条", flush=True)
        except BaseException as error:
            save_json(state_path, {**state, "status": "failed", "error": str(error)})
            raise
    result = summary_rows(records)
    save_json(folder / "timing_summary.json", result)
    save_json(state_path, {**state, "status": "completed", "num_requests": len(records),
                           "raw_sha256": sha256(raw_path), "config_sha256": sha256(out / "config.json")
                           if (out / "config.json").is_file() else None})
    return result


def main(argv=None):
    from run_stage3_benchmark import benchmark_inputs, make_predictor, single_request

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage3_benchmark.json")
    parser.add_argument("--run", type=Path, required=True, help="保存计时文件的实验目录")
    parser.add_argument("--split", action="append", help="可重复指定拆分，默认取配置项 timing.splits")
    args = parser.parse_args(argv)
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    manifest, profile, cfg = benchmark_inputs(config)
    out = args.run.resolve()
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "timing_config.json", config)
    for split in args.split if args.split else cfg["timing"]["splits"]:
        measure_split(out, manifest, profile, cfg, split, make_predictor, single_request)


if __name__ == "__main__":
    main()
