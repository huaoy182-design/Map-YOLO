"""从本地官方归档解压目录生成可复现的 VisDrone 拆分、标注和统计。"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from run_experiment import ROOT, save_json, sha256
from map_yolo.visdrone import (
    CLASS_NAMES,
    category_names,
    coco_split,
    describe,
    geometry_audit,
    load_frames,
    source_fingerprint,
    split_frames,
    yolo_labels,
)


DATASET_SOURCE = "https://github.com/VisDrone/VisDrone-Dataset"
EVALUATION_TOOLKIT = "https://github.com/VisDrone/VisDrone2018-DET-toolkit"
COCO_SPLITS = ("development", "parameters", "train_monitor", "train_pilot", "official_val")


def export_training(destination, final_dir, train, monitor):
    """只导出训练来源的图像和标签。复制图像可保护原始解压内容。"""
    for split, frames in (("train", train), ("val", monitor)):
        images = destination / "images" / split
        labels = destination / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for frame in frames:
            shutil.copyfile(frame.image, images / frame.image.name)
            (labels / frame.annotation.name).write_text(yolo_labels(frame), encoding="utf-8")
    # JSON 是 YAML 的子集，可直接被 Ultralytics 读取，也能稳妥保留 Windows 路径。
    save_json(destination / "dataset.yaml", dict(path=final_dir.as_posix(), train="images/train",
                                               val="images/val", names=list(CLASS_NAMES)))


def prepare_visdrone(train_root, val_root, output, *, export_yolo=False, train_archive=None,
                     val_archive=None, strict_counts=True, seed=42, dev_count=50,
                     parameter_count=50, pilot_train_count=1200, monitor_count=80,
                     max_probe_per_group=5):
    """发布完整拆分目录。中途失败时保留输入，且不产生看似完成的输出。"""
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"输出目录已存在，请指定新目录：{output}")
    train = load_frames(train_root, "train")
    val = load_frames(val_root, "val")
    if strict_counts and (len(train), len(val)) != (6471, 548):
        raise ValueError(f"官方图片应为训练 6471 张、验证 548 张，实得 {len(train)}、{len(val)}")
    settings = dict(seed=seed, dev_count=dev_count, parameter_count=parameter_count,
                    pilot_train_count=pilot_train_count, monitor_count=monitor_count,
                    max_probe_per_group=max_probe_per_group)
    splits = split_frames(train, val, **settings)
    sources = {}
    for name, frames, archive in (("train", train, train_archive), ("val", val, val_archive)):
        sources[name] = dict(
            image_root=frames[0].image.parent.as_posix(),
            annotation_root=frames[0].annotation.parent.as_posix(),
            image_count=len(frames),
            content_sha256=source_fingerprint(frames),
            archive=archive.resolve().as_posix() if archive else None,
            archive_sha256=sha256(archive) if archive else None,
        )

    manifest = dict(
        schema_version=1, dataset_source=DATASET_SOURCE, evaluation_toolkit=EVALUATION_TOOLKIT,
        settings=settings, sources=sources, categories=category_names(),
        split_policy={"scene_group": "first_seven_digits_before_first_underscore",
                      "hold_back_unselected_frames": True,
                      "val_group_overlap_excluded_from_train": True,
                      "probe_order": ["development", "parameters", "train_monitor"],
                      "training_monitor_source": "official_train"},
        splits={
            name: dict(source="val" if name == "official_val" else "train",
                       files=[frame.image.name for frame in split],
                       groups=sorted({frame.scene_id for frame in split}))
            for name, split in splits.items()
        },
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="visdrone-", dir=output.parent) as temporary:
        build = Path(temporary) / "data"
        build.mkdir()
        save_json(build / "splits.json", manifest)
        for name in COCO_SPLITS:
            save_json(build / f"{name}.json", coco_split(splits[name]))
        sources_and_splits = {"official_train": train, **splits}
        save_json(build / "statistics.json", {name: describe(split) for name, split in sources_and_splits.items()})
        with (build / "geometry_audit.jsonl").open("w", encoding="utf-8") as stream:
            for name, frames in (("train", train), ("val", val)):
                for record in geometry_audit(frames, name):
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        if export_yolo:
            export_training(build / "yolo", output / "yolo", splits["train_pilot"], splits["train_monitor"])
        build.rename(output)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=ROOT.parent / "VisDrone2019-DET-train")
    parser.add_argument("--val", type=Path, default=ROOT.parent / "VisDrone2019-DET-val")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/stage3/data/visdrone")
    parser.add_argument("--train-archive", type=Path)
    parser.add_argument("--val-archive", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dev-count", type=int, default=50)
    parser.add_argument("--parameter-count", type=int, default=50)
    parser.add_argument("--pilot-train-count", type=int, default=1200)
    parser.add_argument("--monitor-count", type=int, default=80)
    parser.add_argument("--max-probe-per-group", type=int, default=5)
    parser.add_argument("--export-yolo", action="store_true")
    args = vars(parser.parse_args())
    train_root, val_root = args.pop("train"), args.pop("val")
    manifest = prepare_visdrone(train_root, val_root, **args)
    counts = ", ".join(f"{name}={len(split['files'])}" for name, split in manifest["splits"].items())
    print(f"VisDrone 拆分完成 {counts}")
