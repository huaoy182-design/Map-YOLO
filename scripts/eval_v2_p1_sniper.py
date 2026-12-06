"""Evaluate Map-YOLO v2 Priority 1 checkpoints against v1 Sniper-NWD on VisDrone official_val."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_controlled_fusion_and_testdev as controlled
from run_revision_experiments import REPLAY_GROUPS, VARIANTS, Revision, _quality_rows
from run_route_b_final_benchmark import ROUTES
from stage4_common import save_json

P1_OUT = ROOT / "runs/v2_research/p1_sniper_p2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t0-1280-weights", type=Path, default=controlled.DEFAULT_T0_1280)
    parser.add_argument("--official-image-root", type=Path)
    parser.add_argument("--testdev-image-root", type=Path)
    args = parser.parse_args()

    revision = Revision(args)
    p345_pt = P1_OUT / "Sniper_p345_nwdtal_e15_s42/weights/last.pt"
    p234_pt = P1_OUT / "Sniper_p234_nwdtal_e20_s42/weights/last.pt"

    settings = dict(
        revision.settings,
        weights=dict(
            revision.settings["weights"],
            Sniper_P345_NWDTAL=str(p345_pt),
            Sniper_P234_NWDTAL=str(p234_pt),
        ),
    )
    groups, configs = [], dict(revision.configs)
    for name, model in (
        ("Sniper_NWD_v1", "SniperNWD"),
        ("Sniper_P345_NWDTAL", "Sniper_P345_NWDTAL"),
    ):
        groups.append(controlled.FusionGroup(name, replace(ROUTES[7], name=name, sniper=model), VARIANTS))
        configs[name] = revision.configs[ROUTES[7].name]

    gt, _, _ = revision.split("official_val")
    report, _ = _quality_rows(gt, settings, groups, configs)
    rows = report["rows"]
    csv_path = P1_OUT / "p1_sniper_v2_official_val.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    save_json(P1_OUT / "p1_sniper_v2_official_val.json", report)
    print(f"Saved P1 evaluation to {csv_path}")


if __name__ == "__main__":
    main()
