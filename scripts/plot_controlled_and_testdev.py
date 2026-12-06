"""Plot controlled 2x2x5 fusion isolation (official_val) and frozen test-dev iso-FP vs P90 latency."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs/route_b/final"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    val = {r["method"]: r for r in load_rows(FINAL / "controlled_fusion_val.csv")}
    td_q = {r["method"]: r for r in load_rows(FINAL / "frozen_testdev_summary.csv")}
    td_t = {r["method"]: r for r in load_rows(FINAL / "frozen_testdev_timing.csv")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), dpi=200)

    # Panel (a): 2x2x5 Same-Weight Same-Window Fusion Isolation on official_val
    groups = [
        ("G1_T0_p3_pack960", "G1: T0_640\nP3-pack960\n(4 win)"),
        ("G2_Sniper_p3_pack960", "G2: SniperNWD\nP3-pack960\n(4 win)"),
        ("G3_T0_sahi640", "G3: T0_640\nSAHI-640\n(5.2 tiles)"),
        ("G4_Sniper_sahi640", "G4: SniperNWD\nSAHI-640\n(5.2 tiles)"),
    ]
    fusions = [
        ("NMS", "NMS", "#5D6D7E"),
        ("WBF", "WBF", "#E67E22"),
        ("SCAHI_f5", "SCAHI (f=5)", "#5499C7"),
        ("SCAHI_f13", "SCAHI (f=13)", "#1F618D"),
        ("CTCF", "CTCF (lost=0)", "#1B9E77"),
    ]
    x = np.arange(len(groups))
    width = 0.155
    for idx, (fkey, flabel, color) in enumerate(fusions):
        offset = (idx - 2.0) * width
        vals = [100.0 * float(val[f"{gprefix}_{fkey}"]["tiny_ap50_95"]) for gprefix, _ in groups]
        bars = ax1.bar(x + offset, vals, width=width * 0.92, color=color, label=flabel, zorder=3)
        for bx, v in zip(bars, vals):
            if v >= 12.7:
                ax1.text(bx.get_x() + bx.get_width() / 2, v + 0.18, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#154360")

    b2_640 = 100.0 * float(val["B2_T0_640@1280"]["tiny_ap50_95"])
    b2_1280 = 100.0 * float(val["B2_T0_1280@1280"]["tiny_ap50_95"])
    ax1.axhline(b2_640, color="#7F8C8D", ls=":", lw=1.2, label=f"Full 1280 (T0_640): {b2_640:.2f}%")
    ax1.axhline(b2_1280, color="#C0392B", ls="--", lw=1.3, label=f"Full 1280 (T0_1280): {b2_1280:.2f}%")
    ax1.set_xticks(x)
    ax1.set_xticklabels([glabel for _, glabel in groups], fontsize=8.2)
    ax1.set_ylim(7.0, 14.2)
    ax1.set_ylabel("Tiny AP50:95 (%)")
    ax1.set_title("(a) Controlled Same-Weight Same-Window Factorial (official_val)")
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=7.1, ncol=2, frameon=True)

    # Panel (b): Frozen Independent VisDrone-test-dev (1,610 imgs): Iso-FP Tiny Recall vs P90 Latency
    ref_fp = float(td_q["B2_T0_1280@1280"]["ref_tiny_fp_per_image"])
    points = [
        ("B0_T0_640@512", "Full 512", "s", "#34495E", (7, -3)),
        ("B1_T0_640@640", "Full 640", "s", "#34495E", (7, -3)),
        ("B2_T0_640@1280", "Full 1280 (T0_640)", "s", "#34495E", (7, -11)),
        ("B2_T0_1280@1280", "Full 1280 (T0_1280)", "s", "#C0392B", (7, 4)),
        ("RB7_Sniper_pack672_CTCF", "RB7 pack672 CTCF\n(7.99 GFLOPs)", "o", "#1B9E77", (7, -12)),
        ("G2_Sniper_p3_pack960_CTCF", "RB8 pack960 CTCF\n(P90=26.6 ms)", "o", "#1B9E77", (7, -6)),
        ("G2_Sniper_p3_pack960_SCAHI_f13", "G2 pack960 SCAHI-f13\n(AP=8.55%, P90=55.6 ms)", "D", "#1F618D", (-92, -24)),
        ("G3_T0_sahi640_NMS", "SAHI-640 NMS\n(36.9 GFLOPs)", "^", "#E67E22", (-76, 8)),
        ("G3_T0_sahi640_SCAHI_f13", "SAHI-640 SCAHI-f13\n(P90=70.4 ms)", "^", "#A04000", (-52, -24)),
    ]
    for m, label, marker, color, (dx, dy) in points:
        px = float(td_t[m]["p90_ms"])
        py = 100.0 * float(td_q[m]["tiny_recall_at_tiny_fp_ref"])
        ax2.scatter(px, py, s=66, marker=marker, color=color, zorder=4)
        ax2.annotate(label, (px, py), xytext=(dx, dy), textcoords="offset points",
                     fontsize=7.7, color=color, fontweight="bold" if "RB" in label or "T0_1280" in label else "normal")

    ax2.axvline(35.0, color="#C0392B", ls="--", lw=1.2, alpha=0.85)
    ax2.text(35.8, 12.5, "35 ms P90 real-time deadline", color="#C0392B",
             fontsize=7.8, rotation=90, va="bottom", ha="left")
    ax2.set_xlim(6, 78)
    ax2.set_ylim(11, 36.5)
    ax2.set_xlabel("CUDA Graph FP16 P90 end-to-end latency (ms)")
    ax2.set_ylabel(f"Iso-FP Tiny Recall @ {ref_fp:.2f} Tiny FP/img (%)")
    ax2.set_title("(b) Untouched VisDrone-test-dev (1,610 imgs): Iso-FP Recall vs P90")
    ax2.grid(alpha=0.3)

    fig.suptitle("Causal Fusion Isolation & Frozen Independent Test-Dev Confirmation (1,610 Unseen Images)",
                 fontweight="bold", fontsize=10.4)
    fig.tight_layout()
    out = FINAL / "figures/controlled_fusion_and_testdev.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
