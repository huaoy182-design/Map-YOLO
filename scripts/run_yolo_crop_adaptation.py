"""固定搜索窗口与全图 1280 主分支，隔离 320 px 局部输入微调的收益。"""

import hashlib
from json import JSONDecodeError
from pathlib import Path
import time
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from eval_scale_specialization import CONF_GRID
from prepare_sniper_crops import IGNORE_CLASS, ObjectBox, crop_labels
from run_yolo_training_pilot import train_arm, validate
from stage4_common import ROOT, image_path, imread, load_preds, read_json, save_json, sha256
from study_multires import propose

from map_yolo.dual_branch import fuse_preserving
from map_yolo.ranked_regions import centered_window
from map_yolo.recall_metrics import false_positives, match_split
from map_yolo.stage3_detector import Predictor, predict_windows, tiny_predictions


def windows_for(image, policy):
    """所有训练及评价窗口只由图像像素决定。"""
    job = dict(method="average", size=policy["low_size"])
    _, windows, _, _ = propose(image, job, policy)
    if not windows:
        h, w = image.shape[:2]
        windows = [centered_window((w // 2, h // 2, w // 2, h // 2), image.shape, policy["crop_side"])]
    return windows


def transformed_labels(source, image_shape, window):
    """几何相交后转换类别，窗边严重截断的框仅提供忽略监督。"""
    h, w = image_shape[:2]
    boxes = []
    for line in source.splitlines():
        category, x, y, bw, bh = map(float, line.split())
        if not category.is_integer() or not 0 <= category <= IGNORE_CLASS:
            raise ValueError("训练标签的类别越界")
        xywh = ((x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h)
        boxes.append(ObjectBox(xywh, int(category), xywh[2] * xywh[3]))
    cw, ch = window[2] - window[0], window[3] - window[1]
    labels = crop_labels(boxes, window)
    lines = [f"{cat} {(x + bw / 2) / cw:.8f} {(y + bh / 2) / ch:.8f} {bw / cw:.8f} {bh / ch:.8f}\n"
             for cat, (x, y, bw, bh) in labels]
    return "".join(lines), sum(cat < IGNORE_CLASS for cat, _ in labels), len(labels)


def crop_dataset(source, output, policy, seed):
    meta = source / "manifest.json"
    plan = dict(source_manifest_sha256=sha256(meta), window_policy=policy, seed=seed)
    target = output / "crop-dataset"
    if target.exists():
        if read_json(target / "origins.json")["plan"] != plan:
            raise ValueError("当前的局部裁剪配置与已存在的数据不一致")
        return target / "dataset.yaml"
    manifest, origins = {}, {}
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary) / "dataset"
        for split, rows in read_json(meta).items():
            manifest[split], origins[split] = [], []
            for subdir in ("images", "labels"):
                (stage / subdir / split).mkdir(parents=True)
            for row in rows:
                name = row["file"]
                image = imread(source / "images" / split / name)
                windows = windows_for(image, policy)
                # 每张原图只取一个窗口，占用和全图臂相同的图像数与训练步数。
                ranking = int.from_bytes(hashlib.sha256(f"{seed}:{name}".encode()).digest()[:4], "little")
                window = windows[ranking % len(windows)]
                x1, y1, x2, y2 = window
                stem = Path(name).stem
                image_name = stem + ".png"
                ok, buffer = cv2.imencode(".png", image[y1:y2, x1:x2])
                if not ok:
                    raise ValueError(f"裁剪编码失败：{name}")
                buffer.tofile(stage / "images" / split / image_name)
                label = stage / "labels" / split / (stem + ".txt")
                raw = (source / "labels" / split / label.name).read_text(encoding="utf-8")
                text, positive, total = transformed_labels(raw, image.shape, window)
                label.write_text(text, encoding="utf-8")
                manifest[split].append(dict(file=image_name, label_sha256=sha256(label)))
                origins[split].append(dict(frame=name, window=window, positive=positive, ignored=total - positive))
        settings = read_json(source / "dataset.yaml")
        save_json(stage / "dataset.yaml", dict(settings, path=target.as_posix()))
        save_json(stage / "manifest.json", manifest)
        save_json(stage / "origins.json", dict(plan=plan, origins=origins))
        stage.replace(target)
    return target / "dataset.yaml"


def as_rows(array, *, conf=.25, cap=300):
    entries = array[array[:, 4] >= conf]
    ranked = entries[(-entries[:, 4]).argsort(kind="stable")][:cap]
    return [dict(xyxy=row[:4].tolist(), confidence=float(row[4]), class_id=int(row[5])) for row in ranked]


def matching_state(gt, anchor, local, policy):
    """全图预测分数编码在高半区，保证先完成全图原有的匹配。"""
    joined = {}
    for i, base in anchor.items():
        all_boxes = fuse_preserving(base, local[i], iou_threshold=policy["fuse_iou"], max_det=policy["max_det"])
        encoded = []
        for k, box in enumerate(all_boxes):
            confidence = box["confidence"] / 2
            score = .5 + confidence if k < len(base) else min(confidence, np.nextafter(.5, 0.))
            encoded.append((*box["xyxy"], score, box["class_id"]))
        joined[i] = np.asarray(encoded, dtype=float).reshape(-1, 6)
    return match_split(gt, joined, ref_size=policy["low_size"], iou=policy["match_iou"])


def score_curve(gt, anchor, local, policy, base_fp):
    """一次匹配后在同样的置信度网格统计各工作点。"""
    objects, states = matching_state(gt, anchor, local, policy)
    tiny = [o for o in objects if o["ref_side"] < policy["tiny_px"]]
    missed_ids = {o["annotation_id"] for o in tiny if o["conf_cls"] is None or o["conf_cls"] < 0.5}
    curve = []
    for threshold in (.001, *CONF_GRID, 1.01):
        # 分数 >=0.5 保留所有全图框。1.01 的局部阈值对应空补检。
        cutoff = min(threshold / 2, .5)
        recovered = [o["annotation_id"] for o in tiny if o["annotation_id"] in missed_ids
                     and o["conf_cls"] is not None and o["conf_cls"] >= cutoff]
        fp = false_positives(states, cutoff, "cls")["fp_per_image"]
        curve.append(dict(crop_confidence=threshold, missed_tiny=len(missed_ids), recovered_tiny=len(recovered),
                          recovered_ids=recovered, overall_fp_per_image=fp, added_fp_per_image=fp - base_fp))
    return curve


def predict_local(splits, checkpoints, policy, output):
    models = {name: Predictor(path, 0, policy["low_size"], policy["ap_conf"], .7, 300)
              for name, path in checkpoints.items()}
    # 用冻结的历史 T0 1280 原始预测，保持两组的强主分支逐框一致。
    archive = ROOT / "runs/stage4/resolution/T0_640-20261201-082354"
    results = {name: {} for name in checkpoints}
    anchors = {}
    for split, gt in splits.items():
        stored = load_preds(archive / f"{split}-1280.pkl.gz")
        if set(stored) != {row["id"] for row in gt["images"]}:
            raise ValueError("旧全图预测与当前评价清单不一致")
        anchors[split] = dict(archive_sha256=sha256(archive / f"{split}-1280.pkl.gz"),
                              images=len(stored))
        base = {i: as_rows(arr) for i, arr in stored.items()}
        base_only = {i: np.asarray([(*b["xyxy"], b["confidence"], b["class_id"]) for b in rows]).reshape(-1, 6)
                     for i, rows in base.items()}
        _, base_states = match_split(gt, base_only, ref_size=policy["low_size"], iou=policy["match_iou"])
        base_fp = false_positives(base_states, 0, "cls")["fp_per_image"]
        local = {name: {} for name in checkpoints}
        windows_by_id = {}
        for row in gt["images"]:
            image = imread(image_path(gt, row))
            windows = windows_for(image, policy)
            windows_by_id[row["id"]] = windows
            for name, predictor in models.items():
                predictions = [entry for batch in predict_windows(image, windows, predictor, policy["batch"]) for entry in batch]
                local[name][row["id"]] = tiny_predictions(predictions, image.shape, policy["low_size"], policy["tiny_px"])
        save_json(output / f"windows-{split}.json", windows_by_id)
        save_json(output / f"raw-tiny-crop-{split}.json", local)
        for name in checkpoints:
            results[name][split] = score_curve(gt, base, local[name], policy, base_fp)
        anchors[split].update(fp_per_image=base_fp, mean_windows=sum(map(len, windows_by_id.values())) / len(windows_by_id))
    return results, anchors


def main():
    from run_yolo_scaled_pair import load_protocol

    plan, config = load_protocol()
    base_output = ROOT / config["output"]
    # 等待配对训练写完最后的摘要，单 GPU 不并行启动第二个训练器。
    deadline = time.monotonic() + 550
    while True:
        path = base_output / "scaled-summary.json"
        if path.exists():
            try:
                first = read_json(path)
                break
            except JSONDecodeError:
                pass  # 全图实验正在刷新摘要。
        if time.monotonic() > deadline:
            raise TimeoutError("全图配对实验还未结束")
        time.sleep(5)
    frozen = read_json(base_output / "protocol-lock.json")["config"]
    choice = first["selected_for_crop"]
    output = base_output / "crop-ablation"
    output.mkdir(parents=True, exist_ok=True)
    policy = read_json(ROOT / "configs/multi_resolution.json")
    policy.update(crop_side=plan["crop_side"], crop_budgets=[plan["crop_windows"]])
    dataset = crop_dataset((ROOT / frozen["dataset"]).parent, output, policy, plan["sample_seed"])
    crop_config = {**frozen, "dataset": str(dataset), "output": str(output),
                   "train": {**frozen["train"], "optimizer": choice}}
    weights, _, _, splits, metadata = validate(crop_config)
    local_checkpoint = train_arm("local-320", 0, crop_config, weights, dataset, output, metadata)
    full_checkpoint = base_output / "training" / choice / "weights/last.pt"
    results, anchors = predict_local(splits, {"full-training": full_checkpoint, "local-320": local_checkpoint}, policy, output)
    selected = {}
    budget = plan["max_added_fp_per_image"]
    for name, splits_result in results.items():
        qualified = [r for r in splits_result["parameters"] if r["added_fp_per_image"] <= budget + 1e-9]
        row = max(qualified, key=lambda r: (r["recovered_tiny"], -r["added_fp_per_image"], r["crop_confidence"]))
        selected[name] = dict(parameters=row, development=next(r for r in splits_result["development"]
                                                               if r["crop_confidence"] == row["crop_confidence"]))
    change = selected["local-320"]["development"]["recovered_tiny"] - selected["full-training"]["development"]["recovered_tiny"]
    param_change = selected["local-320"]["parameters"]["recovered_tiny"] - selected["full-training"]["parameters"]["recovered_tiny"]
    eligible = (change >= plan["min_added_tiny_targets"] and param_change >= 0 and all(
        v["development"]["added_fp_per_image"] <= budget + 1e-9 for v in selected.values()))
    save_json(output / "summary.json", dict(optimizer=choice, eligible=eligible, development_net_gain=change,
                                           parameter_net_gain=param_change,
                                           anchors=anchors, selected=selected, curves=results))
    print(f"CROP_EVALUATED {'repeat' if eligible else 'reject_recipe'} gain={change}", flush=True)


if __name__ == "__main__":
    main()
