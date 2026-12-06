from __future__ import annotations

import csv
import struct
import tempfile
import unittest
from pathlib import Path

from scripts.plot_step1_ctcf_results import (
    C_BUDGET_METHODS,
    LADDER_METHODS,
    STAGE_ORDER,
    generate_all_figures,
)


def _read_png_dimensions(png_path: Path) -> tuple[int, int]:
    data = png_path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise AssertionError(f"{png_path} is not a valid PNG file")
    width, height = struct.unpack(">II", data[16:24])
    return width, height


def _write_synthetic_csvs(tmp_dir: Path) -> tuple[Path, Path]:
    det_path = tmp_dir / "detection.csv"
    wf_path = tmp_dir / "waterfall.csv"

    det_fieldnames = [
        "stage",
        "method",
        "tiny_ap50_95",
        "regular_ap50_95",
        "all_fp_per_image",
        "recovered",
    ]
    det_rows = [
        {
            "stage": "baseline",
            "method": "base-0",
            "tiny_ap50_95": "0.0192",
            "regular_ap50_95": "0.1902",
            "all_fp_per_image": "14.81",
            "recovered": "0",
        }
    ]
    for s_idx, stage in enumerate(STAGE_ORDER):
        for m_idx, method in enumerate(LADDER_METHODS):
            det_rows.append(
                {
                    "stage": stage,
                    "method": method,
                    "tiny_ap50_95": f"{0.022 + 0.004 * s_idx + 0.002 * m_idx:.4f}",
                    "regular_ap50_95": f"{0.184 + 0.004 * s_idx + 0.0005 * m_idx:.4f}",
                    "all_fp_per_image": f"{20.0 + 3.0 * (3 - s_idx) + 2.0 * m_idx:.2f}",
                    "recovered": str(800 + 300 * s_idx + 400 * m_idx),
                }
            )

    with det_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=det_fieldnames)
        writer.writeheader()
        writer.writerows(det_rows)

    wf_fieldnames = [
        "split",
        "budget",
        "s3b_crop_work_recognized",
        "s4_legacy_fused_recovered",
    ]
    wf_rows = [
        {
            "split": "official_val",
            "budget": budget,
            "s3b_crop_work_recognized": str(1400 + 1000 * idx),
            "s4_legacy_fused_recovered": str(800 + 600 * idx),
        }
        for idx, budget in enumerate(C_BUDGET_METHODS)
    ]

    with wf_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=wf_fieldnames)
        writer.writeheader()
        writer.writerows(wf_rows)

    return det_path, wf_path


class TestPlotStep1Ctcf(unittest.TestCase):
    def test_generate_figures_on_synthetic_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            det_csv, wf_csv = _write_synthetic_csvs(tmp_dir)
            out_dir = tmp_dir / "figures"

            fig1, fig2 = generate_all_figures(det_csv, wf_csv, out_dir, dpi=220)

            for fig_path in (fig1, fig2):
                self.assertTrue(fig_path.exists())
                self.assertGreater(fig_path.stat().st_size, 10_000)
                w, h = _read_png_dimensions(fig_path)
                self.assertEqual((w, h), (int(11.6 * 220), int(4.4 * 220)))

    def test_generate_figures_on_real_data(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        det_csv = repo_root / "runs/step1_ctcf/detection-official_val-ctcf.csv"
        wf_csv = repo_root / "runs/step1_ctcf/waterfall/waterfall_table.csv"
        self.assertTrue(det_csv.exists())
        self.assertTrue(wf_csv.exists())

        with tempfile.TemporaryDirectory() as tmp:
            fig1, fig2 = generate_all_figures(det_csv, wf_csv, Path(tmp), dpi=220)
            for fig_path in (fig1, fig2):
                self.assertTrue(fig_path.exists())
                self.assertGreater(fig_path.stat().st_size, 20_000)
                w, h = _read_png_dimensions(fig_path)
                self.assertGreater(w, 2000)
                self.assertGreater(h, 800)


if __name__ == "__main__":
    unittest.main()
