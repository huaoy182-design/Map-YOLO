"""验证续跑只使用已完成分块，并按原名单顺序拼接 gzip。"""

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import continue_stage3_quality


class QualityResumeTests(unittest.TestCase):
    def test_reuses_completed_chunks_and_keeps_every_record_in_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            weights, dataset = run / "weights.pt", run / "split.json"
            weights.touch()
            dataset.write_text("{}", encoding="utf-8")
            cfg = dict(weights=str(weights), dataset=str(dataset), methods=["A"])
            (run / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
            hashes = dict(weight_sha256=continue_stage3_quality.sha256(weights),
                          data_sha256=continue_stage3_quality.sha256(dataset))
            (run / "manifest.json").write_text(json.dumps(hashes), encoding="utf-8")
            images = [run / f"image-{n}.jpg" for n in range(5)]

            def make_chunk(selected, split, config, profile, out, combinations):
                self.assertEqual(combinations, {("A", 0)})
                out.mkdir()
                for score in ("work", "ap"):
                    with gzip.open(out / f"A-0-{score}.jsonl.gz", "wt", encoding="utf-8") as stream:
                        for image in selected:
                            stream.write(json.dumps({"image": image.name}) + "\n")

            with patch.object(continue_stage3_quality, "benchmark_inputs", return_value=({}, {}, cfg)), \
                 patch.object(continue_stage3_quality, "image_paths", return_value=images), \
                 patch.object(continue_stage3_quality, "quality_split", side_effect=make_chunk) as infer:
                continue_stage3_quality.run_chunks(run, "official_val", 2)
                continue_stage3_quality.run_chunks(run, "official_val", 2)
            self.assertEqual(infer.call_count, 3)
            with gzip.open(run / "official_val/A-0-work.jsonl.gz", "rt", encoding="utf-8") as stream:
                self.assertEqual([json.loads(line)["image"] for line in stream], [p.name for p in images])
