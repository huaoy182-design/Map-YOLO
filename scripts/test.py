"""运行单元测试；加 --integration 会再加载真实权重，运行并核对配置中的所有基线。"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

from run_experiment import ROOT, launch, sha256


def verify(folder):
    """逐条验证落盘的实测结果，包括原图坐标边界、显存字段和重复次数。"""
    from PIL import Image

    def read(name):
        return json.loads((folder / name).read_text(encoding="utf-8"))

    cfg = read("config.json")
    manifest = read("manifest.json")
    if manifest["status"] != "completed":
        raise ValueError("实验未完成")
    profiled = manifest.get("schema_version", 1) >= 2
    if profiled and manifest["sha256_config"] != sha256(folder / "config.json"):
        raise ValueError("落盘配置的指纹异常")
    for mode in cfg["modes"]:
        rows = [json.loads(line) for line in (folder / mode / "predictions.jsonl")
                .read_text(encoding="utf-8").splitlines()]
        summaries = read(f"{mode}/summary.json")
        if len(rows) != len(cfg["images"]) * cfg["repeats"] or len(summaries) != len(cfg["images"]):
            raise ValueError(f"{mode} 记录数错误")
        for index, name in enumerate(cfg["images"]):
            traces = [r for r in rows if r["image_index"] == index]
            summary = summaries[index]
            if [r["repeat"] for r in traces] != list(range(1, cfg["repeats"] + 1)):
                raise ValueError("重复编号异常")
            if (summary["image"], summary["mode"], summary["repeats"]) != (name, mode, len(traces)):
                raise ValueError("摘要的输入、模式或次数异常")
            if summary["detection_counts"] != [len(r["detections"]) for r in traces]:
                raise ValueError("记录与摘要的检测框数不一致")
            with Image.open(folder / mode / f"{index:03d}.png") as overlay:
                width, height = overlay.size
                overlay.verify()
            times = [r["e2e_ms"] for r in traces]
            for key, stat in (("min_ms", min), ("max_ms", max), ("median_ms", statistics.median),
                              ("mean_ms", statistics.mean)):
                if not math.isclose(summary[key], stat(times)):
                    raise ValueError(f"记录与摘要的 {key} 不一致")
            for r in traces:
                if r["image"] != name or r["mode"] != mode or not (0 < r["e2e_ms"] < math.inf):
                    raise ValueError("图像、方法或耗时异常")
                if (r["width"], r["height"]) != (width, height):
                    raise ValueError("记录的原图尺寸与带框图不一致")
                allocated, reserved = r["peak_allocated_mib"], r["peak_reserved_mib"]
                if cfg["device"] == "cpu":
                    if (allocated, reserved) != (None, None):
                        raise ValueError("CPU 记录有 GPU 显存值")
                elif not 0 < allocated <= reserved < math.inf:
                    raise ValueError("显存记录异常")
                if profiled:
                    verify_profile(r, summary, cfg["device"])
                for box in r["detections"]:
                    x1, y1, x2, y2 = box["xyxy"]
                    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                            and 0 <= box["confidence"] <= 1 and type(box["class_id"]) is int
                            and box["class_id"] >= 0):
                        raise ValueError(f"无效的检测框：{box}")
            for key in ("peak_allocated_mib", "peak_reserved_mib"):
                measured = [r[key] for r in traces if r[key] is not None]
                if summary[f"max_{key}"] != max(measured, default=None):
                    raise ValueError(f"记录与摘要的显存 {key} 不一致")
            if profiled and not math.isclose(summary["mean_inference_ms"],
                                                statistics.mean(r["inference_ms"] for r in traces)):
                raise ValueError("记录与摘要的模型推理时间不一致")


def verify_profile(record, summary, device):
    """检查模型耗时属于同一轮 E2E，并检查实际模型输入和切片统计。"""
    if record["device"] != device or not 0 < record["inference_ms"] <= record["e2e_ms"]:
        raise ValueError("实际推理设备或分段耗时异常")
    slices, standard = record["slice_count"], record["standard_passes"]
    if (slices, standard) != (summary["slice_count"], summary["standard_passes"]):
        raise ValueError("记录与摘要的切片数或全图推理次数不一致")
    if (record["mode"] == "full" and (slices, standard) != (0, 1)) or (
        record["mode"] == "sahi" and (slices < 1 or standard not in (0, 1))
    ):
        raise ValueError("全图或切片推理次数异常")
    if record["model_inputs"] != slices + standard or not 0 < record["model_batches"] <= record["model_inputs"]:
        raise ValueError("YOLO 批次数或处理输入数异常")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--integration", action="store_true")
    action.add_argument("--verify-run", type=Path, help="只校验已有结果目录")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    args = parser.parse_args()
    if args.verify_run:
        verify(args.verify_run)
        print(f"已有推理记录核对通过 {args.verify_run}")
        sys.exit(0)
    # 测试进程退出后释放 CUDA 上下文，避免干扰后面的真实推理。
    cmd = [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"]
    tested = subprocess.run(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            encoding="utf-8", env=dict(os.environ, PYTHONPATH=str(ROOT / "src"),
                                                       PYTHONUTF8="1", PYTHONIOENCODING="utf-8"))
    print(tested.stdout, end="", flush=True)
    tested.check_returncode()
    if args.integration:
        folder = launch(args.config)
        # 即使后续文件核验失败，也留存已经完成的单元测试输出。
        test_log = folder / "tests.log"
        test_log.write_text(tested.stdout, encoding="utf-8")
        try:
            verify(folder)
        except Exception as exc:
            with test_log.open("a", encoding="utf-8") as log:
                log.write(f"\n真实推理输出校验失败：{exc}\n")
            raise
        with test_log.open("a", encoding="utf-8") as log:
            log.write("\n真实推理输出校验通过\n")
        print(f"真实推理记录核对通过 {folder}")
