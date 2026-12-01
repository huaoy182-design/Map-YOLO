"""逐项核对可选加速 AP 与官方 pycocotools，保持正式评价文件不变。"""

import argparse
import time
from importlib.metadata import version
from pathlib import Path

import cv2

from evaluate_stage3_benchmark import (
    MODEL_TO_VISDRONE, ROOT, _selector, pair_files, prepare_visdrone_evaluation, publish_json,
    read_json, read_predictions, score_predictions, sha256,
)


BACKENDS = ("pycocotools", "faster-coco-eval")
AP_FIELDS = ("ap50", "ap50_95")


def compare(run, split, take):
    """只复用已验证指纹的正式输出，另一后端使用相同原始预测独立计算。"""
    config_path = run / "config.json"
    manifest = read_json(run / "manifest.json")
    cfg = read_json(config_path)
    dataset_path = ROOT / cfg["dataset"]
    config_sha, dataset_sha = sha256(config_path), sha256(dataset_path)
    if (config_sha, dataset_sha) != (manifest["config_sha256"], manifest["data_sha256"]):
        raise ValueError("配置或数据集清单与冻结清单不同")
    label_path = dataset_path.parent / f"{split}.json"
    label_sha = sha256(label_path)
    labels = read_json(label_path)
    images = labels["images"]
    outputs = []
    cv2.setNumThreads(1)
    for (method, budget), (work_path, ap_path) in sorted(pair_files(run / split, take).items()):
        file = run / "evaluation" / split / f"{method}-{budget}.json"
        cached = read_json(file) if file.is_file() else None
        canonical = dict(label_sha256=label_sha, config_sha256=config_sha, split_sha256=dataset_sha,
                         work_sha256=sha256(work_path), ap_sha256=sha256(ap_path))
        if cached and any(cached["fingerprint"].get(k) != v for k, v in canonical.items()):
            raise ValueError(f"正式评价指纹不同：{file}")
        common = dict(images=images, max_det=cfg["max_det"], budget=budget)
        work, _, _ = read_predictions(work_path, conf=cfg["operating_conf"], **common)
        ap, _, _ = read_predictions(ap_path, conf=cfg["ap_conf"], **common)
        truth, predictions, _ = prepare_visdrone_evaluation(labels, {"work": work, "ap": ap},
                                                             category_id_map=MODEL_TO_VISDRONE)
        results, elapsed_ms = {}, {}
        for backend in BACKENDS:
            if cached and cached["fingerprint"]["backend"] == backend:
                results[backend] = cached
                elapsed_ms[backend] = None
            else:
                start = time.perf_counter_ns()
                results[backend], _ = score_predictions(truth, predictions["work"], predictions["ap"], cfg, backend)
                elapsed_ms[backend] = (time.perf_counter_ns() - start) / 1e6
        official, fast = (results[backend] for backend in BACKENDS)
        scopes = zip([official["overall"], official["tiny"], *official["bins"]],
                     [fast["overall"], fast["tiny"], *fast["bins"]], strict=True)
        pairs = [(reference[key], accelerated[key]) for reference, accelerated in scopes for key in AP_FIELDS]
        if any((a is None) != (b is None) for a, b in pairs):
            raise ValueError(f"后端的 AP 缺失标记不同：{method}-{budget}")
        delta = max((abs(a - b) for a, b in pairs if a is not None), default=0)
        if delta > 1e-14 or official["matched_ids"] != fast["matched_ids"]:
            raise ValueError(f"后端的 AP 或工作点目标编号不同：{method}-{budget}，AP 差 {delta}")
        outputs.append(dict(method=method, budget=budget, compared_ap_fields=len(pairs),
                            maximum_abs_ap_difference=delta, score_ms=elapsed_ms, **canonical))
        print(f"AP 核对 {method}-{budget}，最大差 {delta:.3g}", flush=True)
    return dict(split=split, image_count=len(images), versions={backend: version(backend) for backend in BACKENDS},
                compared_pairs=len(outputs), maximum_abs_ap_difference=max(
                    (row["maximum_abs_ap_difference"] for row in outputs), default=0), pairs=outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="parameters")
    parser.add_argument("--take", type=_selector, nargs="+")
    args = parser.parse_args()
    report = compare(args.run, args.split, args.take)
    publish_json(args.run / f"ap-backend-parity-{args.split}.json", report)
