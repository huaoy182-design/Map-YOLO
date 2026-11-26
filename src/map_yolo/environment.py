"""记录当前解释器、依赖和设备，另用小算子实测 CUDA 二进制兼容性。"""

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

import torch


def _command_output(args):
    """外部工具是可选项，机器缺少该命令时在记录中写 null。"""
    if not shutil.which(args[0]):
        return None
    try:
        return subprocess.check_output(
            args, text=True, errors="replace", timeout=10, stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_environment():
    """采集运行信息，返回可直接保存为 JSON 的字典。"""
    packages = {}
    for name in ("torch", "torchvision", "ultralytics", "sahi", "opencv-python", "numpy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None

    devices = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            devices.append({
                "index": index,
                "name": props.name,
                "compute_capability": list(torch.cuda.get_device_capability(index)),
                "total_memory_mib": round(props.total_memory / 1024**2, 2),
            })
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "cuda_available": torch.cuda.is_available(),
        "torch_cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "torch_compiled_architectures": torch.cuda.get_arch_list(),
        "gpus": devices,
        "nvidia_smi_gpu_driver": _command_output([
            "nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv,noheader"
        ]),
        "nvcc_version": _command_output(["nvcc", "--version"]),
    }


def check_operators(device):
    """在指定设备上做矩阵乘法和 torchvision NMS，并核对数值。"""
    from torchvision.ops import nms

    values = torch.tensor([[1.0, 2.0], [3.0, 4.0]], device=device)
    actual = (values @ values).cpu().tolist()
    # 相同的两个框只保留高分框，索引应为 0。
    boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0]] * 2, device=device)
    scores = torch.tensor([0.9, 0.5], device=device)
    keep = nms(boxes, scores, 0.5).cpu().tolist()
    if actual != [[7, 10], [15, 22]] or keep != [0]:
        raise RuntimeError(f"算子结果异常：matmul={actual}, nms={keep}")
    return {"device": str(values.device), "matmul": actual, "nms_keep": keep, "passed": True}


def main(argv=None):
    """独立执行兼容性检查，失败时返回非零退出码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda:0"], default="cuda:0")
    parser.add_argument("--output", type=Path, help="可选 JSON 保存路径")
    args = parser.parse_args(argv)
    report = collect_environment()
    try:
        report["operator_check"] = check_operators(args.device)
    except (ImportError, RuntimeError, AssertionError, OSError) as exc:
        report["operator_check"] = {"device": args.device, "passed": False, "error": str(exc)}
    content = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8")
    print(content)
    return 0 if report["operator_check"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
