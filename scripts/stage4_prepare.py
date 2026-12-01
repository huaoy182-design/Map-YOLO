"""第四阶段训练数据：导出第三阶段已划定的完整训练池，并把忽略框单独编码。

训练池 = 第三阶段 splits.json 的 train_remainder（与开发、参数、监测、官方验证的序列组均不相交）。
标签文件中 0–9 为 VisDrone 十类正例；类别 10 表示不应作为背景负样本的区域：
官方 0 类忽略区、score=0 的同类忽略框和 11 类 others。是否使用类别 10 由训练损失决定，
对照组在损失中丢弃这些行，与第三阶段训练完全一致（它们按背景处理）。
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from map_yolo.visdrone import CLASS_NAMES, coco_split, load_frames, yolo_labels  # noqa: E402
from run_experiment import save_json, sha256  # noqa: E402

IGNORE_CLASS = len(CLASS_NAMES)


def ignore_lines(frame):
    lines = []
    for label in frame.labels:
        if label.bbox is None or label.kind == "annotations":
            continue
        x, y, w, h = label.bbox
        values = ((x + w / 2) / frame.width, (y + h / 2) / frame.height, w / frame.width, h / frame.height)
        lines.append(f"{IGNORE_CLASS} " + " ".join(f"{v:.9f}" for v in values) + "\n")
    return "".join(lines)


def link(source: Path, target: Path):
    """同盘硬链接，避免复制 4,000 多张原图；失败时退回复制。"""
    try:
        os.link(source, target)
    except OSError:
        import shutil
        shutil.copyfile(source, target)


def main(args):
    splits = json.loads((ROOT / "runs/stage3/data/visdrone/splits.json").read_text(encoding="utf-8"))
    out = ROOT / args.output
    if out.exists():
        raise FileExistsError(out)
    frames = {f.image.name: f for f in load_frames(Path(splits["sources"]["train"]["image_root"]).parent, "train")}
    pool = [frames[n] for n in splits["splits"]["train_remainder"]["files"]]
    monitor = [frames[n] for n in splits["splits"]["train_monitor"]["files"]]
    pilot = set(splits["splits"]["train_pilot"]["files"])
    held = {n for k in ("development", "parameters", "train_monitor", "official_overlap_train")
            for n in splits["splits"][k]["files"]}
    names = {f.image.name for f in pool}
    if names & held:
        raise ValueError("训练池与留出拆分重叠")
    groups = {f.scene_id for f in pool}
    for k in ("development", "parameters", "train_monitor", "official_val"):
        if groups & set(splits["splits"][k]["groups"]):
            raise ValueError(f"训练池与 {k} 共享序列组")
    stats = dict(pool_images=len(pool), pilot_subset=len(pilot & names), monitor_images=len(monitor),
                 positives=0, ignore_boxes=0)
    for split, items, with_ignore in (("train", pool, True), ("val", monitor, False)):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
        for f in items:
            link(f.image, out / "images" / split / f.image.name)
            text = yolo_labels(f)
            if split == "train":
                stats["positives"] += text.count("\n")
            if with_ignore:
                extra = ignore_lines(f)
                stats["ignore_boxes"] += extra.count("\n")
                text += extra
            (out / "labels" / split / f.annotation.name).write_text(text, encoding="utf-8")
    save_json(out / "dataset.yaml", dict(path=out.as_posix(), train="images/train", val="images/val",
                                         names=list(CLASS_NAMES)))
    save_json(out.parent / "train_pool.json", coco_split(pool))
    save_json(out.parent / "prepare_manifest.json", dict(
        splits_sha256=sha256(ROOT / "runs/stage3/data/visdrone/splits.json"), ignore_class=IGNORE_CLASS,
        source_split="train_remainder", monitor_split="train_monitor", **stats))
    print(json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="runs/stage4/data/yolo")
    main(parser.parse_args())
