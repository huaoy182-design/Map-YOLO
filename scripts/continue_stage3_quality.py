"""把正式验证预测分为可恢复的块。每块完成后保存，最后拼接 gzip 成员。"""

import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from predict_visdrone import image_paths
from run_experiment import ROOT, save_json, sha256
from run_stage2 import read_json
from run_stage3_benchmark import benchmark_inputs, budgets_for, quality_split


def run_chunks(run, split, chunk_size):
    if chunk_size < 1:
        raise ValueError("分块大小须为正整数")
    cfg = read_json(run / "config.json")
    manifest = read_json(run / "manifest.json")
    if (sha256(ROOT / cfg["weights"]) != manifest["weight_sha256"]
            or sha256(ROOT / cfg["dataset"]) != manifest["data_sha256"]):
        raise ValueError("权重或数据清单指纹与第一次对照不一致")
    dataset, profile, resolved = benchmark_inputs(cfg)
    images = image_paths(dataset, split)
    completed = run / "quality_chunks" / split
    completed.mkdir(parents=True, exist_ok=True)
    selections = {(method, budget) for method in cfg["methods"] for budget in budgets_for(method, cfg)}
    filenames = [f"{method}-{budget}-{score}.jsonl.gz" for method, budget in sorted(selections)
                 for score in ("work", "ap")]
    fingerprint = dict(config_sha256=sha256(run / "config.json"), chunk_size=chunk_size,
                       code_sha256={name: sha256(ROOT / name) for name in (
                           "scripts/continue_stage3_quality.py", "scripts/run_stage3_benchmark.py",
                           "src/map_yolo/benchmark_windows.py", "src/map_yolo/stage3_detector.py",
                           "src/map_yolo/multiscale_residual.py", "src/map_yolo/dual_branch.py",
                       )})
    plan_path = completed / "plan.json"
    if plan_path.is_file() and read_json(plan_path) != fingerprint:
        raise ValueError("恢复运行时应使用同一代码、配置和分块大小")
    save_json(plan_path, fingerprint)
    chunks = []
    for offset in range(0, len(images), chunk_size):
        selected = images[offset:offset + chunk_size]
        path = completed / f"{offset:05}"
        expected = {"images": [p.name for p in selected]}
        chunks.append(path)
        if path.is_dir():
            if read_json(path / "chunk.json") != expected or any(not (path / f).is_file() for f in filenames):
                raise ValueError(f"已存分块不完整：{path}")
            print(f"复用 {split} {offset + 1}–{offset + len(selected)}", flush=True)
            continue
        with TemporaryDirectory(prefix="infer-", dir=completed) as temp_dir:
            build = Path(temp_dir) / "build"
            print(f"推理 {split} {offset + 1}–{offset + len(selected)}/{len(images)}", flush=True)
            quality_split(selected, split, resolved, profile, build, selections)
            save_json(build / "chunk.json", expected)
            build.rename(path)
    destination = run / split
    destination.mkdir(exist_ok=True)
    for name in filenames:
        output = destination / name
        tmp = destination / (name + ".joining")
        # gzip 支持多个独立成员。拼接压缩字节即可保持逐行结果。
        with tmp.open("wb") as stream:
            for chunk in chunks:
                with (chunk / name).open("rb") as raw:
                    shutil.copyfileobj(raw, stream, length=2**20)
        tmp.replace(output)
    save_json(destination / "quality_manifest.json", dict(completed=True, images=len(images),
              configurations=len(selections), files=len(filenames), **fingerprint))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--split", default="official_val", choices=("parameters", "official_val"))
    parser.add_argument("--chunk-size", type=int, default=50)
    args = parser.parse_args()
    run_chunks(args.run, args.split, args.chunk_size)
