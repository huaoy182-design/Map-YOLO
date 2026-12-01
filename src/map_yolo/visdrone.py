"""VisDrone2019-DET 的标注转换、按序列划分与尺度统计。"""

import hashlib
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


CLASS_NAMES = (
    "pedestrian", "people", "bicycle", "car", "van", "truck",
    "tricycle", "awning-tricycle", "bus", "motor",
)
SIZE_EDGES = (2, 4, 8, 16, 32, 64)


@dataclass(frozen=True, slots=True)
class Annotation:
    raw_bbox: tuple[int, int, int, int]
    bbox: tuple[int, int, int, int] | None
    score: int
    category_id: int
    truncation: int
    occlusion: int
    source_line: int

    @property
    def kind(self):
        """空间忽略、实例忽略和其他类别保留为不同的集合。"""
        if self.category_id == 0:
            return "ignored_regions"
        if self.category_id == 11:
            return "other_annotations"
        return "annotations" if self.score == 1 else "ignored_annotations"


@dataclass(frozen=True, slots=True)
class Frame:
    id: int
    image: Path
    annotation: Path
    width: int
    height: int
    scene_id: str
    labels: tuple[Annotation, ...]


def scene_id(name: str) -> str:
    """使用文件名前七位序列码。该字段不推断地点或语义场景。"""
    prefix, sep, _ = Path(name).stem.partition("_")
    if not sep or len(prefix) != 7 or not prefix.isascii() or not prefix.isdecimal():
        raise ValueError(f"文件名不含 VisDrone 七位序列码：{name}")
    return prefix


def clip_xywh(box, width: int, height: int):
    """裁切到半开图像边界。如果在图内无正面积便返回 None。"""
    x, y, w, h = box
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + w), min(height, y + h)
    if left >= right or top >= bottom:
        return None
    return left, top, right - left, bottom - top


def read_annotations(path: Path, width: int, height: int) -> tuple[Annotation, ...]:
    """保留原始整数和行号。零面积及越界行在转换时单独报告。"""
    labels = []
    for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            fields = line.strip().rstrip(",").split(",")
            x, y, w, h, score, category, truncation, occlusion = map(int, fields)
            if score not in (0, 1) or not 0 <= category <= 11:
                raise ValueError("非法分数或类别")
        except ValueError as error:
            raise ValueError(f"无法解析标注 {path}:{i}，应含八个整数") from error
        original = (x, y, w, h)
        labels.append(Annotation(original, clip_xywh(original, width, height), score, category,
                                 truncation, occlusion, i))
    return tuple(labels)


def load_frames(root: Path, split: str) -> list[Frame]:
    """从发布归档的原始目录读取图像头和 TXT，兼容解压后的同名双层目录。"""
    root = root.resolve()
    for parent in (root, root / f"VisDrone2019-DET-{split}"):
        if (parent / "images").is_dir() and (parent / "annotations").is_dir():
            break
    else:
        raise FileNotFoundError(f"找不到 {split} 的 images 与 annotations 目录：{root}")
    images = sorted(p for p in (parent / "images").glob("*.jpg") if p.is_file())
    annotations = {p.stem: p for p in (parent / "annotations").glob("*.txt") if p.is_file()}
    if not images or {p.stem for p in images} != set(annotations):
        raise ValueError(f"图像与 TXT 标注须一一对应：{parent}")
    frames = []
    for identifier, path in enumerate(images, 1):
        with Image.open(path) as image:
            w, h = image.size
        annotation = annotations[path.stem]
        frames.append(Frame(identifier, path, annotation, w, h, scene_id(path.name),
                            read_annotations(annotation, w, h)))
    return frames


def _group_probe(
    groups: dict[str, list[Frame]], count: int, max_per_group: int, rng: random.Random,
) -> list[Frame]:
    """逐组抽取少量图。用过一个组后，保留它的其余帧，避免落入其他拆分。"""
    picked = []
    keys = sorted(groups)
    rng.shuffle(keys)
    for key in keys:
        group = groups.pop(key)
        picked.extend(rng.sample(group, min(len(group), max_per_group, count - len(picked))))
        if len(picked) == count:
            return sorted(picked, key=lambda frame: frame.id)
    raise ValueError(f"满足序列隔离的样本不足，请求 {count} 张，取得 {len(picked)} 张")


def split_frames(
    train: list[Frame],
    val: list[Frame],
    *,
    seed: int = 42,
    dev_count: int = 50,
    parameter_count: int = 50,
    pilot_train_count: int = 1200,
    monitor_count: int = 80,
    max_probe_per_group: int = 5,
) -> dict[str, list[Frame]]:
    """官方 val 全量保留。阻止任何已作开发、调参或监测的序列流入训练。"""
    counts = (dev_count, parameter_count, pilot_train_count, monitor_count, max_probe_per_group)
    if any(type(count) is not int or count < 1 for count in counts):
        raise ValueError("拆分张数和每序列上限须为正整数")
    rng = random.Random(seed)
    val_groups = {frame.scene_id for frame in val}
    group_pool = defaultdict(list)
    official_overlap_train = []
    for frame in sorted(train, key=lambda f: f.id):
        if frame.scene_id in val_groups:
            official_overlap_train.append(frame)
        else:
            group_pool[frame.scene_id].append(frame)
    development = _group_probe(group_pool, dev_count, max_probe_per_group, rng)
    parameters = _group_probe(group_pool, parameter_count, max_probe_per_group, rng)
    monitor = _group_probe(group_pool, monitor_count, max_probe_per_group, rng)
    remainder = sorted((frame for group in group_pool.values() for frame in group), key=lambda f: f.id)
    if len(remainder) < pilot_train_count:
        raise ValueError(f"独立训练池仅 {len(remainder)} 张，无法抽取 {pilot_train_count} 张")
    pilot = sorted(rng.sample(remainder, pilot_train_count), key=lambda f: f.id)
    used = {frame.id for split in (development, parameters, monitor, remainder, official_overlap_train)
            for frame in split}
    reserved = sorted((frame for frame in train if frame.id not in used), key=lambda f: f.id)
    return dict(development=development, parameters=parameters, train_monitor=monitor, train_remainder=remainder,
                train_pilot=pilot, reserved_train=reserved, official_overlap_train=official_overlap_train,
                official_val=list(val))


def category_names() -> list[dict]:
    """保留 VisDrone 的正式类别编号，YOLO 导出时单独转成零起始编号。"""
    return [{"id": i, "name": name} for i, name in enumerate(CLASS_NAMES, 1)]


def annotation_record(label: Annotation, image_id: int, row_id: int) -> dict:
    w, h = label.bbox[2:] if label.bbox is not None else (0, 0)
    return dict(id=row_id, image_id=image_id, category_id=label.category_id, bbox=label.bbox,
                raw_bbox=label.raw_bbox, area=w * h, score=label.score, truncation=label.truncation,
                occlusion=label.occlusion, source_line=label.source_line,
                iscrowd=int(label.kind == "ignored_annotations"))


def coco_split(frames: list[Frame]) -> dict:
    """生成带坐标审计信息的 COCO 风格记录，忽略框单独留存。"""
    data = dict(image_root=frames[0].image.parent.as_posix(), categories=category_names(),
                images=[], annotations=[], ignored_regions=[], ignored_annotations=[], other_annotations=[])
    for frame in frames:
        data["images"].append(dict(id=frame.id, file_name=frame.image.name,
                                   width=frame.width, height=frame.height, scene_id=frame.scene_id))
        for label in frame.labels:
            if label.bbox is not None:
                # 图像编号、行号可跨同一来源的多个拆分复核，且不需改变官方标注。
                row_id = (frame.id << 32) + label.source_line
                data[label.kind].append(annotation_record(label, frame.id, row_id))
    return data


def geometry_audit(frames: list[Frame], split: str):
    """列出几何变化的原始整数。原 TXT 继续充当完整原始记录。"""
    for frame in frames:
        for label in frame.labels:
            if label.bbox != label.raw_bbox:
                record = annotation_record(label, frame.id, (frame.id << 32) + label.source_line)
                reason = "no_visible_area" if label.bbox is None else "clipped"
                yield dict(split=split, file_name=frame.image.name, reason=reason, **record)


def source_fingerprint(frames: list[Frame]) -> str:
    """把有序相对文件名和每个文件的 SHA-256 组成整个数据源的指纹。"""
    tree = hashlib.sha256()
    for frame in frames:
        for subdir, path in (("images", frame.image), ("annotations", frame.annotation)):
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            tree.update(f"{subdir}/{path.name}\t{digest}\n".encode("utf-8"))
    return tree.hexdigest()


def effective_scales(width: int, height: int, imgsz: int) -> tuple[float, float]:
    """返回缩放后内容在 x、y 两个方向的比例，填充不会改变内容尺度。"""
    gain = imgsz / max(width, height)
    return max(1, round(width * gain)) / width, max(1, round(height * gain)) / height


def _size_bin(value: float) -> str:
    lower = 0
    for upper in SIZE_EDGES:
        if value < upper:
            return f"[{lower},{upper})"
        lower = upper
    return f"[{lower},inf)"


def describe(frames: list[Frame], sizes: tuple[int, ...] = (640, 1280)) -> dict:
    """按尺寸、类别及序列汇总可用的正样本，也统计忽略和裁边行。"""
    dimensions = Counter()
    counts = Counter()
    raw_categories = Counter()
    valid_categories = Counter()
    groups = defaultdict(Counter)
    hist = {key: defaultdict(Counter) for key in ("original", *(str(size) for size in sizes))}
    for frame in frames:
        dimensions[f"{frame.width}x{frame.height}"] += 1
        group = groups[frame.scene_id]
        group["images"] += 1
        scales = {"original": (1, 1), **{
            str(size): effective_scales(frame.width, frame.height, size) for size in sizes
        }}
        for label in frame.labels:
            raw_categories[label.category_id] += 1
            if label.bbox is None:
                counts["no_visible_area"] += 1
                continue
            if label.bbox != label.raw_bbox:
                counts["clipped"] += 1
            counts[label.kind] += 1
            if label.kind != "annotations":
                continue
            group["annotations"] += 1
            group[f"class_{label.category_id}"] += 1
            valid_categories[label.category_id] += 1
            w, h = label.bbox[2:]
            for key, (sx, sy) in scales.items():
                scaled_w, scaled_h = w * sx, h * sy
                equivalent = _size_bin(math.sqrt(scaled_w * scaled_h))
                hist[key]["equivalent"][equivalent] += 1
                hist[key]["short_edge"][_size_bin(min(scaled_w, scaled_h))] += 1
                hist[key]["width"][_size_bin(scaled_w)] += 1
                hist[key]["height"][_size_bin(scaled_h)] += 1
                hist[key][f"equivalent_class_{label.category_id}"][equivalent] += 1
    fields = ("annotations", "ignored_regions", "ignored_annotations", "other_annotations", "clipped", "no_visible_area")
    return dict(images=len(frames), image_dimensions=dict(dimensions), scene_groups={k: dict(v) for k, v in groups.items()},
                row_counts={key: counts[key] for key in fields}, raw_categories=dict(raw_categories),
                positive_categories={str(i): valid_categories[i] for i in range(1, 11)},
                size_histograms={k: {name: dict(counter) for name, counter in h.items()} for k, h in hist.items()})


def yolo_labels(frame: Frame) -> str:
    """由可见正例生成 cls xc yc w h。类别从 0 开始，坐标各自在 [0, 1]。"""
    lines = []
    for label in frame.labels:
        if label.kind == "annotations" and label.bbox is not None:
            x, y, w, h = label.bbox
            values = ((x + w / 2) / frame.width, (y + h / 2) / frame.height, w / frame.width, h / frame.height)
            coords = " ".join(f"{value:.9f}" for value in values)
            lines.append(f"{label.category_id - 1} {coords}\n")
    return "".join(lines)
