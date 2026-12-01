"""验证固定延迟上限的选参规则和正式验证数据的隔离。"""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from select_stage3_latency import expected_pairs, join_settings, launch, select_settings, sha256


def settings(methods, budgets, ceilings):
    return dict(methods=methods, budgets=budgets,
                timing=dict(latency_ceilings_ms=ceilings, images_per_split=1, repeats=1))


def results(quality, latency):
    return ({key: {"tiny_ap50_95": value} for key, value in quality.items()},
            {key: {"median_e2e_ms": value} for key, value in latency.items()})


class StageThreeLatencyTests(unittest.TestCase):
    def test_each_family_maximizes_ap_and_breaks_ties_by_time_then_budget(self):
        config = settings(["A", "G"], [1, 4, 8], [40, 50, 100])
        quality, elapsed = results({("A", 0): 0.1, ("G", 1): 0.2, ("G", 4): 0.2, ("G", 8): 0.4},
                                   {("A", 0): 5, ("G", 1): 45, ("G", 4): 45, ("G", 8): 75})
        rows = {(row["ceiling_ms"], row["method"]): row for row in select_settings(quality, elapsed, config)}
        self.assertEqual(rows[40, "G"]["status"], "no_eligible")
        self.assertTrue(rows[40, "A"]["parameter_winner"])
        self.assertEqual(rows[50, "G"]["budget"], 1)
        self.assertEqual(rows[100, "G"]["budget"], 8)

    def test_random_family_averages_ap_and_requires_every_seed_to_be_admissible(self):
        config = settings(["D7", "D19", "D42"], [1, 8], [50, 100])
        quality, elapsed = results(
            {("D7", 1): 0.2, ("D19", 1): 0.1, ("D42", 1): 0.3,
             ("D7", 8): 0.4, ("D19", 8): 0.5, ("D42", 8): 0.6},
            {("D7", 1): 12, ("D19", 1): 14, ("D42", 1): 20,
             ("D7", 8): 20, ("D19", 8): 20, ("D42", 8): 60},
        )
        narrow, wide = select_settings(quality, elapsed, config)
        self.assertEqual((narrow["budget"], wide["budget"]), (1, 8))
        self.assertEqual(wide["parameter_tiny_ap50_95"], 0.5)
        self.assertEqual(wide["parameter_median_e2e_ms"], 60)

    def test_official_quality_and_timing_never_reselect_the_setting(self):
        config = settings(["G"], [1, 8], [50])
        quality, elapsed = results({("G", 1): 0.1, ("G", 8): 0.2}, {("G", 1): 10, ("G", 8): 30})
        selection = select_settings(quality, elapsed, config)
        official_quality, official_timing = results({("G", 1): 0.5, ("G", 8): 0.3},
                                                   {("G", 1): 10, ("G", 8): 51})
        row, = join_settings(selection, official_quality, official_timing)
        self.assertEqual(row["budget"], 8)
        self.assertEqual(row["official_tiny_ap50_95"], 0.3)
        self.assertFalse(row["official_meets_ceiling"])

    def test_freeze_records_provenance_and_rejects_incomplete_matrix(self):
        config = settings(["A", "G"], [1], [50])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            split = root / "parameters"
            split.mkdir()
            cfg_path = root / "config.json"
            cfg_path.write_text(json.dumps(config), encoding="utf-8")
            digest = sha256(cfg_path)
            (root / "manifest.json").write_text(json.dumps({"config_sha256": digest}), encoding="utf-8")
            rows = sorted(expected_pairs(config))
            raw = split / "timing.jsonl"
            raw.write_text("{}\n{}\n", encoding="utf-8")
            (split / "timing_manifest.json").write_text(json.dumps(dict(
                status="completed", split="parameters", raw_sha256=sha256(raw), config_sha256=digest,
                num_requests=2)), encoding="utf-8")
            (split / "timing_summary.json").write_text(json.dumps([
                dict(method=method, budget=budget, num_requests=1, median_e2e_ms=10)
                for method, budget in rows]), encoding="utf-8")
            (root / "evaluation-parameters.json").write_text(json.dumps(dict(
                split="parameters", annotation_fingerprint=dict(config_sha256=digest),
                evaluated_pairs=2)), encoding="utf-8")
            quality = root / "evaluation-parameters.csv"
            quality.write_text("method,budget,tiny_ap50_95\nA,0,0.1\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                launch(root, False)
            with quality.open("a", encoding="utf-8") as stream:
                stream.write("G,1,0.2\n")
            launch(root, False)
            launch(root, False)
            selection = json.loads((root / "latency_selection.json").read_text(encoding="utf-8"))
            self.assertEqual(selection["parameter_sha256"]["evaluation-parameters.csv"], sha256(quality))
            with (root / "latency_selection.csv").open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
