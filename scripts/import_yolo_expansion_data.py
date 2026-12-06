"""导入已下载的公开数据。各数据集保留自己的类别空间和拆分。"""

import argparse
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import shutil
import tarfile
import zipfile

from stage4_common import ROOT, save_json, sha256
from map_yolo.visdrone import coco_split, load_frames


BASE = ROOT / "data/expansion"
ARCHIVES = BASE / "archives"
DOTA_NAMES = ("plane", "ship", "storage tank", "baseball diamond", "tennis court", "basketball court",
              "ground track field", "harbor", "bridge", "large vehicle", "small vehicle", "helicopter",
              "roundabout", "soccer ball field", "swimming pool")
SOURCES = {
    "dota8": "https://github.com/ultralytics/assets/releases/download/v0.0.0/dota8.zip",
    "vedai": "https://downloads.greyc.fr/vedai/",
    "visdrone_testdev": "https://github.com/ultralytics/assets/releases/download/v0.0.0/VisDrone2019-DET-test-dev.zip",
}


def copy_member(stream, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as out:
        shutil.copyfileobj(stream, out)


def hbb(category, xs, ys):
    """将已归一化的四角转成裁到图内的轴对齐框。"""
    left, right = max(0., min(xs)), min(1., max(xs))
    top, bottom = max(0., min(ys)), min(1., max(ys))
    if right <= left or bottom <= top:
        raise ValueError("裁边后目标框面积为零")
    return f"{category} {(left + right) / 2:.8f} {(top + bottom) / 2:.8f} {right - left:.8f} {bottom - top:.8f}\n"


def zip_dataset(source, stage, *, visdrone):
    counts = Counter()
    with zipfile.ZipFile(source) as archive:
        for member in archive.infolist():
            parts = PurePosixPath(member.filename).parts
            if any(part in ("..", "/") or "\\" in part or ":" in part for part in parts):
                raise ValueError(f"ZIP 中有非法路径：{member.filename}")
            if member.is_dir():
                continue
            if visdrone and len(parts) == 3 and parts[1] in ("images", "annotations"):
                kind, name = parts[1:]
                if Path(name).suffix.lower() == (".jpg" if kind == "images" else ".txt"):
                    with archive.open(member) as payload:
                        copy_member(payload, stage / kind / name)
            if not visdrone and len(parts) == 4:
                kind, split, name = parts[1:]
                if split not in ("train", "val"):
                    continue
                if kind == "images" and name.lower().endswith(".jpg"):
                    with archive.open(member) as payload:
                        copy_member(payload, stage / kind / split / name)
                if kind == "labels" and name.lower().endswith(".txt"):
                    rows = []
                    for line in archive.read(member).decode().splitlines():
                        category, *corners = line.split()
                        coords = list(map(float, corners))
                        if len(coords) != 8 or not 0 <= int(category) < len(DOTA_NAMES):
                            raise ValueError(f"DOTA 标签异常：{name}")
                        rows.append(hbb(int(category), coords[::2], coords[1::2]))
                    target = stage / kind / split / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text("".join(rows), encoding="utf-8")
                    counts[f"{split}_boxes"] += len(rows)
    if visdrone:
        frames = load_frames(stage, "test-dev")
        if len(frames) != 1610:
            raise ValueError(f"VisDrone test-dev 数量错误：{len(frames)}")
        return {"images": len(frames)}, coco_split(frames)
    return dict(counts), None


def vedai_dataset(parts, stage, scratch):
    """只取 RGB。保留正式 fold01，原始类别编码留在审计。"""
    counts = Counter()
    with tarfile.open(parts[0]) as labels:
        split_ids = {
            name: set(labels.extractfile(f"Annotations512/{file}").read().decode().split())
            for name, file in (("train", "fold01.txt"), ("val", "fold01test.txt"))
        }
        if split_ids["train"] & split_ids["val"]:
            raise ValueError("VEDAI fold01 训练与测试重叠")
        image_split = {image: split for split, ids in split_ids.items() for image in ids}
        merged = scratch / "vedai-combined.tar"
        with merged.open("xb") as target:
            for part in parts[1:]:
                with part.open("rb") as stream:
                    shutil.copyfileobj(stream, target)
        with tarfile.open(merged) as images:
            for item in images:
                path = PurePosixPath(item.name)
                image_id, suffix, *_ = path.stem.split("_") + [""]
                if not item.isfile() or suffix.lower() not in ("co", "rgb") or image_id not in image_split:
                    continue
                split = image_split[image_id]
                copy_member(images.extractfile(item), stage / "images" / split / f"{image_id}{path.suffix}")
                rows = []
                raw_name = f"Annotations512/{image_id}.txt"
                for line in labels.extractfile(raw_name).read().decode().splitlines():
                    fields = line.split()
                    if len(fields) != 14:
                        raise ValueError(f"VEDAI 列数错误：{raw_name}")
                    xs = [float(x) / 512 for x in fields[6:10]]
                    ys = [float(y) / 512 for y in fields[10:14]]
                    rows.append(hbb(0, xs, ys))
                    counts[f"raw_category_{fields[3]}"] += 1
                target = stage / "labels" / split / f"{image_id}.txt"
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("".join(rows), encoding="utf-8")
                counts[f"{split}_boxes"] += len(rows)
                counts[f"{split}_images"] += 1
    if any(counts[f"{name}_images"] != len(ids) for name, ids in split_ids.items()):
        raise ValueError("VEDAI RGB 文件与 fold01 期望的图像无法一一匹配")
    return dict(counts)


def import_data(name, files):
    dest = BASE / name
    hashes = {file.name: sha256(file) for file in files}
    audit = dict(source=SOURCES[name], archive_sha256=hashes)
    if dest.is_dir():
        from stage4_common import read_json
        recorded = read_json(dest / "import.json")
        if recorded["archive_sha256"] != hashes:
            raise ValueError(f"输入存档和现有导入不一致：{name}")
        return recorded
    with TemporaryDirectory(dir=BASE) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        if name == "vedai":
            audit.update(vedai_dataset(files, stage, Path(temp)))
        else:
            counts, coco = zip_dataset(files[0], stage, visdrone=name == "visdrone_testdev")
            audit.update(counts)
            if coco is not None:
                coco["image_root"] = str(dest / "images")
                save_json(stage / "coco-testdev.json", coco)
        if name != "visdrone_testdev":
            for split in ("train", "val"):
                images = {p.stem for p in (stage / "images" / split).iterdir()}
                labels = {p.stem for p in (stage / "labels" / split).glob("*.txt")}
                if not images or images != labels or (name == "dota8" and len(images) != 4):
                    raise ValueError(f"图像和标签无法匹配：{name}/{split}")
                audit[f"{split}_images"] = len(images)
            save_json(stage / "dataset.yaml", dict(path=dest.as_posix(), train="images/train", val="images/val",
                                                    names=DOTA_NAMES if name == "dota8" else ("vehicle",)))
        save_json(stage / "import.json", audit)
        stage.replace(dest)
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = {"dota8": ["dota8.zip"], "vedai": ["Annotations512.tar", "Vehicules512.tar.001", "Vehicules512.tar.002"],
              "visdrone_testdev": ["VisDrone2019-DET-test-dev.zip"]}
    parser.add_argument("datasets", nargs="+", choices=tuple(inputs))
    for name in parser.parse_args().datasets:
        print(name, import_data(name, [ARCHIVES / item for item in inputs[name]]), flush=True)
