"""执行三种检测方法，最后单独读取标注并评价。"""

import argparse
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from run_experiment import ROOT, save_json, sha256
from map_yolo.config import load_config
from map_yolo.evaluation import evaluate_candidate_regions, evaluate_method, evaluate_recoveries


MODES = ("full", "sahi", "residual")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_stage2(path):
    cfg = read_json(path)
    template = read_json(ROOT / "configs/stage2.json")
    if not isinstance(cfg, dict) or set(cfg) != set(template):
        raise ValueError("第二阶段配置字段须与 configs/stage2.json 一致")
    for key, value in template.items():
        if isinstance(value, dict) and (not isinstance(cfg[key], dict) or set(cfg[key]) != set(value)):
            raise ValueError(f"第二阶段配置段字段错误：{key}")
    for key in ("baseline_config", "output_root"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"配置路径不能为空：{key}")
    base = load_config(ROOT / cfg["baseline_config"])
    images = cfg["images"]
    if not isinstance(images, list) or not images or any(
        not isinstance(image, str) or not (ROOT / image).is_file() for image in images
    ):
        raise ValueError("images 须列出实际存在的图片路径")
    if len(set(images)) != len(images):
        raise ValueError("images 不能重复")
    base["images"] = images
    for value, minimum in ((cfg["analysis_long_side"], 1), (cfg["crop"]["min_side"], 1),
                           (cfg["crop"]["padding"], 0), (cfg["evaluation"]["max_detections"], 10)):
        if type(value) is not int or value < minimum:
            raise ValueError(f"整数参数无效：{value}")
    ev = cfg["evaluation"]
    for value in (ev["coverage_threshold"], ev["iou_threshold"]):
        if type(value) not in (int, float) or not 0 < value <= 1:
            raise ValueError("覆盖和 IoU 阈值须位于 (0, 1]")
    ap_conf = ev["ap_conf"]
    if ap_conf is not None and (type(ap_conf) not in (int, float) or not 0 <= ap_conf <= base["conf"]):
        raise ValueError("AP 推理阈值须位于 [0, 普通置信度阈值] 或为 null")
    if ev["annotations"] is not None and (not isinstance(ev["annotations"], str) or not ev["annotations"].strip()):
        raise ValueError("标注路径须为字符串或 null")
    return cfg, base


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def summarize(out, base):
    """检测记录按图和方法分组，同时返回首轮结果供正式评价。"""
    outputs, summary = {}, {}
    for mode in MODES:
        rows = read_rows(out / f"{mode}.jsonl")
        if len(rows) != len(base["images"]) * base["repeats"]:
            raise ValueError(f"方法 {mode} 的记录数不正确")
        summary[mode] = []
        outputs[mode] = {}
        for index, image in enumerate(base["images"]):
            traces = [r for r in rows if r["image_index"] == index]
            if [(r["image"], r["repeat"]) for r in traces] != [
                (image, n) for n in range(1, base["repeats"] + 1)
            ]:
                raise ValueError("图片名称或重复编号不一致")
            first = traces[0]
            outputs[mode][index] = first
            for r in traces:
                if not 0 < r["inference_ms"] <= r["e2e_ms"] < math.inf:
                    raise ValueError("模型推理或端到端计时异常")
                if not 0 <= r["crop_area_ratio"] <= min(r["crop_sum_ratio"], 1):
                    raise ValueError("裁剪面积统计异常")
                for d in r["detections"]:
                    x1, y1, x2, y2 = d["xyxy"]
                    if not (0 <= x1 < x2 <= r["width"] and 0 <= y1 < y2 <= r["height"]
                            and 0 <= d["confidence"] <= 1):
                        raise ValueError(f"无效的原图预测框：{d}")
            times = [r["e2e_ms"] for r in traces]
            measured = [r["allocated_mib"] for r in traces if r["allocated_mib"] is not None]
            reserved = [r["reserved_mib"] for r in traces if r["reserved_mib"] is not None]
            summary[mode].append(dict(image=image, repeats=len(traces), mean_e2e_ms=statistics.mean(times),
                                      median_e2e_ms=statistics.median(times), min_e2e_ms=min(times),
                                      max_e2e_ms=max(times),
                                      mean_inference_ms=statistics.mean(r["inference_ms"] for r in traces),
                                      peak_allocated_mib=max(measured, default=None),
                                      peak_reserved_mib=max(reserved, default=None),
                                      candidate_count=first["candidate_count"], crop_count=first["crop_count"],
                                      crop_area_ratio=first["crop_area_ratio"], crop_sum_ratio=first["crop_sum_ratio"],
                                      model_inputs=first["model_inputs"],
                                      detection_counts=[len(r["detections"]) for r in traces],
                                      deterministic_boxes=all(r["detections"] == first["detections"] for r in traces),
                                      deterministic_crops=all(r["crop_boxes"] == first["crop_boxes"] for r in traces)))
    save_json(out / "summary.json", summary)
    return outputs


def match_labels(ground_truth, images, rows):
    """按确切相对路径或唯一文件名连接标注，核对尺寸并排除未参加的图像。"""
    index_to_id = {}
    for label in ground_truth["images"]:
        name = label["file_name"]
        matches = [i for i, image in enumerate(images) if Path(name).as_posix() == Path(image).as_posix()]
        if not matches:
            matches = [i for i, image in enumerate(images) if Path(name).name == Path(image).name]
        if len(matches) > 1:
            raise ValueError(f"标注名称有多个对应实验输入：{name}")
        if matches:
            index, = matches
            if index in index_to_id:
                raise ValueError(f"同一实验输入匹配多个标注图像：{name}")
            if (rows[index]["width"], rows[index]["height"]) != (label["width"], label["height"]):
                raise ValueError(f"图像与标注尺寸不一致：{name}")
            index_to_id[index] = label["id"]
    if not index_to_id:
        raise ValueError("标注文件与实际输入无重合图像")
    ids = set(index_to_id.values())
    selected = {**ground_truth, "images": [im for im in ground_truth["images"] if im["id"] in ids],
                "annotations": [ann for ann in ground_truth["annotations"] if ann["image_id"] in ids]}
    return selected, index_to_id


def evaluate(out, cfg, base, rows):
    """此时三个检测进程均已退出，首次读取标注文件内容。"""
    settings = cfg["evaluation"]
    index_to_id = {}
    ground_truth = None
    if settings["annotations"] is not None:
        source = ROOT / settings["annotations"]
        shutil.copyfile(source, out / "annotations.json")
        ground_truth, index_to_id = match_labels(read_json(out / "annotations.json"), base["images"], rows["full"])

    def boxes(mode, key):
        return {identity: rows[mode][index][key] for index, identity in index_to_id.items()}

    aps = {}
    if settings["ap_conf"] is not None:
        for mode in MODES:
            detections = {r["image_index"]: r["detections"] for r in read_rows(out / f"{mode}.ap.jsonl")}
            aps[mode] = {identity: detections[index] for index, identity in index_to_id.items()}
    threshold = settings["iou_threshold"]
    result = dict(labeled_images=[base["images"][i] for i in index_to_id],
                  annotation_sha256=sha256(out / "annotations.json") if ground_truth is not None else None,
                  score_threshold=base["conf"], ap_conf=settings["ap_conf"], methods={})
    for mode in MODES:
        result["methods"][mode] = evaluate_method(
            ground_truth, boxes(mode, "detections"), aps.get(mode),
            iou_threshold=threshold, max_detections=settings["max_detections"],
        )
    for mode in ("sahi", "residual"):
        result["methods"][mode]["candidate_coverage"] = evaluate_candidate_regions(
            ground_truth, boxes(mode, "crop_boxes"), coverage_threshold=settings["coverage_threshold"],
        )
        result["methods"][mode]["recovery"] = evaluate_recoveries(
            ground_truth, boxes("full", "detections"), boxes(mode, "detections"), iou_threshold=threshold,
        )
    save_json(out / "evaluation.json", result)


def launch(path):
    cfg, base = load_stage2(path)
    now = datetime.now().astimezone()
    out = ROOT / cfg["output_root"] / now.strftime("%Y%m%d-%H%M%S-%f")
    out.mkdir(parents=True)
    save_json(out / "config.json", cfg)
    save_json(out / "baseline.json", base)
    # 工作进程的配置没有标注路径，只保留 AP 复跑需要的置信度阈值。
    detection_cfg = {key: val for key, val in cfg.items() if key != "evaluation"}
    save_json(out / "detector_config.json", dict(detection_cfg, ap_conf=cfg["evaluation"]["ap_conf"]))
    sources = sorted((ROOT / "src/map_yolo").glob("*.py")) + [Path(__file__).resolve()]
    manifest = dict(started=now.isoformat(), status="running",
                    sha256_inputs={name: sha256(ROOT / name) for name in [base["weights"], *base["images"]]},
                    sha256_code={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})
    save_json(out / "manifest.json", manifest)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", PYTHONHASHSEED=str(base["seed"]))
    print(f"输出目录 {out}", flush=True)
    try:
        with (out / "run.log").open("x", encoding="utf-8") as log, (out / "pip-freeze.txt").open("wb") as lock:
            subprocess.run([sys.executable, "-m", "map_yolo.environment", "--device", base["device"],
                            "--output", str(out / "environment.json")], env=env, cwd=ROOT,
                           stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([sys.executable, "-m", "pip", "freeze"], env=env, stdout=lock, check=True)
            for mode in MODES:
                print(f"启动 {mode}", flush=True)
                log.write(f"\n[{mode}]\n")
                log.flush()
                subprocess.run([sys.executable, "-m", "map_yolo.stage2", mode, str(out)], env=env, cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            evaluate(out, cfg, base, summarize(out, base))
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        raise
    finally:
        manifest["finished"] = datetime.now().astimezone().isoformat()
        save_json(out / "manifest.json", manifest)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/stage2.json")
    print(f"实验完成 {launch(parser.parse_args().config)}")
