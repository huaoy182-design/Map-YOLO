"""用临时文件验证配置解析，测试不需要下载权重。"""

import json
import tempfile
import unittest
from pathlib import Path

from map_yolo.config import ROOT, load_config


class ConfigTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = json.loads((ROOT / "configs/baseline.json").read_text(encoding="utf-8"))
        self.cfg.update(weights="权重.pt", images=["示例.png"])
        for name in [self.cfg["weights"], *self.cfg["images"]]:
            (self.root / name).touch()

    def parse(self):
        path = self.root / "config.json"
        path.write_text(json.dumps(self.cfg), encoding="utf-8")
        return load_config(path, root=self.root)

    def test_valid_paths(self):
        self.assertEqual(self.parse(), self.cfg)

    def test_invalid_counts_and_unknown_keys(self):
        for key, value in [("warmup", -1), ("repeats", True), ("imgsz", 0),
                           ("conf", 1.01), ("conff", 0.1), ("device", "cuda:1"),
                           ("modes", ["full", "full"])]:
            with self.subTest(key=key):
                before = self.cfg.copy()
                self.cfg[key] = value
                with self.assertRaises(ValueError):
                    self.parse()
                self.cfg = before

    def test_invalid_overlap(self):
        self.cfg["slicing"]["overlap_height_ratio"] = 1
        with self.assertRaises(ValueError):
            self.parse()

    def test_missing_image(self):
        self.cfg["images"] = ["missing.png"]
        with self.assertRaises(FileNotFoundError):
            self.parse()
