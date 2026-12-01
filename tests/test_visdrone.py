"""用独立的微型归档结构检查 VisDrone 拆分、坐标和标签导出。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from map_yolo.visdrone import coco_split, describe, effective_scales, load_frames, read_annotations, split_frames

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_visdrone import prepare_visdrone


class VisDroneTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def make_split(self, split, groups, *, nested=False):
        root = self.root / split
        content = root / f"VisDrone2019-DET-{split}" if nested else root
        (content / "images").mkdir(parents=True)
        (content / "annotations").mkdir()
        for group in groups:
            for index in range(3):
                stem = f"{group:07d}_{index:05d}_d_{index:07d}"
                Image.new("RGB", (80, 40)).save(content / "images" / f"{stem}.jpg")
                (content / "annotations" / f"{stem}.txt").write_text(
                    "-2,4,6,8,1,4,1,2,\n1,2,8,7,0,0,0,0\n3,4,1,1,0,2,0,0\n"
                    "4,5,5,5,0,11,0,0\n80,9,4,3,1,1,0,0\n", encoding="utf-8",
                )
        return root

    def test_format_clip_and_ignores(self):
        root = self.make_split("val", [4], nested=True)
        frames = load_frames(root, "val")
        result = coco_split(frames)
        self.assertEqual([row["id"] for row in result["categories"]], list(range(1, 11)))
        self.assertEqual(result["images"][0]["scene_id"], "0000004")
        positive = result["annotations"][0]
        self.assertEqual((positive["bbox"], positive["raw_bbox"], positive["category_id"]),
                         ((0, 4, 4, 8), (-2, 4, 6, 8), 4))
        self.assertEqual((positive["truncation"], positive["occlusion"], positive["area"]), (1, 2, 32))
        self.assertEqual(result["ignored_regions"][0]["category_id"], 0)
        self.assertEqual(result["ignored_annotations"][0]["iscrowd"], 1)
        self.assertEqual(result["other_annotations"][0]["category_id"], 11)
        self.assertEqual(describe(frames)["row_counts"]["no_visible_area"], 3)
        self.assertEqual(effective_scales(80, 41, 640), (8, 8))

    def test_malformed_row_reports_line_number(self):
        path = self.root / "bad.txt"
        path.write_text("\n1,2,3,4,1,12,0,0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bad.txt:2"):
            read_annotations(path, 80, 40)

    def test_probes_are_group_disjoint_and_deterministic(self):
        train = load_frames(self.make_split("train", range(1, 7)), "train")
        val = load_frames(self.make_split("val", [6, 10]), "val")
        kwargs = dict(seed=13, dev_count=2, parameter_count=2, pilot_train_count=4, monitor_count=2,
                      max_probe_per_group=2)
        result = split_frames(train, val, **kwargs)
        self.assertEqual(result, split_frames(train[::-1], val, **kwargs))
        self.assertEqual(result["official_val"], val)
        self.assertEqual(len(result["reserved_train"]), 3)
        self.assertEqual(len(result["official_overlap_train"]), 3)
        self.assertEqual(len(result["train_remainder"]), 6)
        self.assertEqual(len(result["train_pilot"]), 4)
        seen = set()
        for key in ("development", "parameters", "train_monitor", "train_remainder", "official_val"):
            groups = {frame.scene_id for frame in result[key]}
            self.assertFalse(seen & groups)
            seen.update(groups)

    def test_pilot_export_uses_train_only_and_preserves_sources(self):
        source_train = self.make_split("train", range(1, 6))
        source_val = self.make_split("val", [6], nested=True)
        target = self.root / "converted"
        raw_val = list(source_val.rglob("*.txt"))
        before = [path.read_bytes() for path in raw_val]
        settings = dict(dev_count=2, parameter_count=2, pilot_train_count=4, monitor_count=2,
                        max_probe_per_group=2)
        manifest = prepare_visdrone(source_train, source_val, target, strict_counts=False,
                                    export_yolo=True, **settings)
        self.assertEqual([path.read_bytes() for path in raw_val], before)
        self.assertEqual(len(manifest["splits"]["official_val"]["files"]), 3)
        self.assertEqual(len(list((target / "yolo/images/train").glob("*.jpg"))), 4)
        exported_val = {path.name for path in (target / "yolo/images/val").glob("*.jpg")}
        self.assertEqual(exported_val, set(manifest["splits"]["train_monitor"]["files"]))
        self.assertFalse(exported_val & set(manifest["splits"]["official_val"]["files"]))
        first = next((target / "yolo/labels/train").glob("*.txt"))
        self.assertEqual(first.read_text(encoding="utf-8").split(), [
            "3", "0.025000000", "0.200000000", "0.050000000", "0.200000000",
        ])
        audit = [json.loads(line) for line in (target / "geometry_audit.jsonl").read_text("utf-8").splitlines()]
        self.assertEqual({row["reason"] for row in audit}, {"clipped", "no_visible_area"})
        self.assertEqual(len(manifest["sources"]["train"]["content_sha256"]), 64)
        with self.assertRaises(FileExistsError):
            prepare_visdrone(source_train, source_val, target, **settings)
        with self.assertRaisesRegex(ValueError, "6471"):
            prepare_visdrone(source_train, source_val, self.root / "partial", **settings)
