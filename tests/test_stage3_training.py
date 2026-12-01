"""验证长期训练的入口、可复现设置和权重记录，使用临时文件和假训练器。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_stage3


class TrainingTests(unittest.TestCase):
    @patch("train_stage3.YOLO")
    def test_final_checkpoint_is_recorded(self, yolo):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights, data, cfg = (root / name for name in ("init.pt", "data.yaml", "config.json"))
            weights.write_bytes(b"initial weights")
            data.write_text("train: images/train", encoding="utf-8")
            cfg.write_text(json.dumps(dict(weights=str(weights), data=str(data),
                                           project=str(root / "training"), epochs=8, seed=42)),
                           encoding="utf-8")

            def produce(project, name, **kwargs):
                path = Path(project) / name / "weights"
                path.mkdir(parents=True)
                (path / "best.pt").write_bytes(b"best")
                (path / "last.pt").write_bytes(b"last")
                self.assertEqual(kwargs["seed"], 42)
                self.assertEqual(kwargs["epochs"], 8)

            yolo.return_value.train.side_effect = produce
            checkpoint = train_stage3.train(cfg)
            self.assertEqual(checkpoint.read_bytes(), b"last")
            report = json.loads((checkpoint.parent.parent / "stage3_training.json").read_text("utf-8"))
            self.assertEqual(report["checkpoint_sha256"], train_stage3.sha256(checkpoint))
