"""困难样本挖掘：用对照模型在训练池（只含训练来源图像）上推理，找出常规及较大目标的漏检图像并过采样。

规则（事先固定）：工作点置信度 0.25、类别无关 IoU 0.5 匹配；常规及较大 = 640 参考等效边长 ≥ 24 px。
每图额外重复次数 = min(2, ceil(漏检数 / 3))。为保持与对照相同的训练迭代总数，轮数按列表长度等比缩短。
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, ROOT, load_preds, load_split, predict_split, save_json, save_preds, sha256  # noqa: E402
from map_yolo.recall_metrics import match_split  # noqa: E402
from map_yolo.stage1 import Stage1Detector  # noqa: E402


def main(a):
    out = OUT / "hardmine" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    gt = load_split("train_pool")
    path = out / f"train_pool-{a.imgsz}.pkl.gz"
    if not path.exists():
        save_preds(path, predict_split(Stage1Detector(a.weights, a.imgsz), gt, conf=0.1, iou=0.7, max_det=1000))
    objects, _ = match_split(gt, load_preds(path), input_size=a.imgsz)
    missed = {}
    total = {}
    for o in objects:
        if o["ref_side"] >= a.min_ref_side:
            total[o["image_id"]] = total.get(o["image_id"], 0) + 1
            if o["conf_any"] is None or o["conf_any"] < a.conf:
                missed[o["image_id"]] = missed.get(o["image_id"], 0) + 1
    names = {im["id"]: im["file_name"] for im in gt["images"]}
    root = ROOT / "runs/stage4/data/yolo/images/train"
    lines, extra = [], {}
    for image_id, name in names.items():
        k = min(2, math.ceil(missed.get(image_id, 0) / 3))
        extra[name] = k
        lines += [str((root / name).as_posix())] * (1 + k)
    (out / "train.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    yaml = dict(path=str((ROOT / "runs/stage4/data/yolo").as_posix()), train=str((out / "train.txt").as_posix()),
                val="images/val", names=["pedestrian", "people", "bicycle", "car", "van", "truck", "tricycle",
                                         "awning-tricycle", "bus", "motor"])
    save_json(out / "dataset.yaml", yaml)
    n_regular = sum(total.values())
    n_missed = sum(missed.values())
    epochs = round(a.base_epochs * len(names) / len(lines))
    save_json(out / "hardmine.json", dict(
        weights=a.weights, weights_sha256=sha256(a.weights), imgsz=a.imgsz, conf=a.conf,
        min_ref_side=a.min_ref_side, train_images=len(names), list_length=len(lines),
        images_with_missed=len(missed), regular_plus_gt=n_regular, regular_plus_missed=n_missed,
        training_recall_regular_plus=1 - n_missed / n_regular, extra_copies_histogram={
            k: sum(1 for v in extra.values() if v == k) for k in (0, 1, 2)},
        equal_iteration_epochs=epochs, base_epochs=a.base_epochs))
    print(dict(images_with_missed=len(missed), missed=n_missed, of=n_regular, list=len(lines), epochs=epochs))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--min-ref-side", type=float, default=24)
    p.add_argument("--base-epochs", type=int, default=30)
    main(p.parse_args())
