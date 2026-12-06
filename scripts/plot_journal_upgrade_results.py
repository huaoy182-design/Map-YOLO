"""Plot VisDrone 3-seed vs SAHI/WBF (CG FP16) and DOTA-v1.0 2K-4K zero-shot transfer."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs/route_b/final"
DOTA = ROOT / "runs/route_b/cross_dataset_dota/dota_2k4k_summary.csv"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main() -> None:
    official = {r["method"]: r for r in load_rows(FINAL / "official_val_summary.csv")}
    cg_fp16 = {r["method"]: r for r in load_rows(FINAL / "cudagraph_timing.csv") if r["precision"] == "FP16"}
    multiseed = {r["method"]: r for r in load_rows(FINAL / "multiseed_summary.csv")}
    ext_q = {r["method"]: r for r in load_rows(FINAL / "external_baselines_official_val.csv")}
    ext_t = {r["method"]: r for r in load_rows(FINAL / "external_baselines_cudagraph_timing.csv")}
    dota = {r["method"]: r for r in load_rows(DOTA)}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), dpi=200)

    # Panel (a): VisDrone official_val 3-seed vs SAHI/WBF & Single-Pass (CG FP16)
    single_a = [
        ("B1_T0_640@640", "Full 640", (7, -3)),
        ("B2_T0_640@1280", "Full 1280", (7, -2)),
    ]
    for m, label, (dx, dy) in single_a:
        x = float(cg_fp16[m]["median_ms"])
        y = 100.0 * float(official[m]["tiny_ap50_95"])
        ax1.scatter(x, y, s=64, marker="s", color="#34495E", zorder=4,
                    label="Single-pass baseline" if m == single_a[0][0] else None)
        ax1.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.3)

    sahi_a = [
        ("SAHI_full_320_NMS", "SAHI-320 NMS\n(16.3 tiles)", (-42, -24)),
        ("SAHI_full_320_WBF", "SAHI-320 WBF", (-68, 7)),
        ("SAHI_full_640_NMS", "SAHI-640 NMS\n(5.2 tiles)", (6, -15)),
        ("SAHI_full_640_WBF", "SAHI-640 WBF", (6, 4)),
    ]
    for m, label, (dx, dy) in sahi_a:
        x = float(ext_t[m]["median_ms"])
        y = 100.0 * float(ext_q[m]["tiny_ap50_95"])
        ax1.scatter(x, y, s=68, marker="^", color="#D95F02", zorder=4,
                    label="External SAHI-Full (same T0)" if m == sahi_a[0][0] else None)
        ax1.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color="#A04000")

    rb_a = [
        ("RB6_p3_cluster_pack640_SniperNWD", "RB6 pack640", (7, -11)),
        ("RB7_p3_cluster_pack672_SniperNWD", "RB7 pack672", (-66, 5)),
        ("RB8_p3_cluster_pack960_SniperNWD", "RB8 pack960\n(3-seed)", (7, -8)),
    ]
    for m, label, (dx, dy) in rb_a:
        x = float(cg_fp16[m]["median_ms"])
        y = 100.0 * float(multiseed[m]["tiny_ap50_95_mean"])
        yerr = 100.0 * float(multiseed[m]["tiny_ap50_95_std"])
        ax1.errorbar(x, y, yerr=yerr, fmt="o", markersize=7.5, capsize=3.5, lw=1.4,
                     color="#1B9E77", ecolor="#0E6251", zorder=5,
                     label="Map-YOLO Route B (3-seed mean±std)" if m == rb_a[0][0] else None)
        ax1.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.3, color="#0E6251", fontweight="bold")

    ax1.axvline(35.0, color="#C0392B", ls="--", lw=1.1, alpha=0.85, label="35 ms real-time budget")
    ax1.set_xlim(5, 62)
    ax1.set_ylim(3.8, 12.1)
    ax1.set_xlabel("CUDA Graph FP16 median end-to-end latency (ms)")
    ax1.set_ylabel("Tiny AP50:95 (%)")
    ax1.set_title("(a) VisDrone official_val: 3-Seed Route B vs SAHI/WBF")
    ax1.grid(alpha=0.3)
    ax1.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel (b): DOTA-v1.0 2K-4K Zero-Shot Cross-Dataset Transfer
    dota_single = [
        ("Full_640", "Full 640", (-4, 9)),
        ("Full_1280", "Full 1280", (6, 4)),
    ]
    for m, label, (dx, dy) in dota_single:
        x = float(dota[m]["gflops"])
        y = 100.0 * float(dota[m]["tiny_ap50"])
        ax2.scatter(x, y, s=64, marker="s", color="#34495E", zorder=4,
                    label="Single-pass baseline" if m == dota_single[0][0] else None)
        ax2.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.3)

    dota_sahi = [
        ("SAHI_grid4_pack672_T0", "SAHI-grid4\n(cov 9.9%)", (6, -15)),
        ("SAHI_full_640_NMS", "SAHI-Full 640\n(19.4 tiles, 108 GFLOPs)", (-108, -18)),
    ]
    for m, label, (dx, dy) in dota_sahi:
        x = float(dota[m]["gflops"])
        y = 100.0 * float(dota[m]["tiny_ap50"])
        ax2.scatter(x, y, s=68, marker="^", color="#D95F02", zorder=4,
                    label="Uniform SAHI baseline" if m == dota_sahi[0][0] else None)
        ax2.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.0, color="#A04000")

    dota_rb = [
        ("RB7_K4_pack672_SniperNWD", "RB7 K4 (320)", (-8, -14)),
        ("RB8_K4_pack960_SniperNWD", "RB8 K4 (320)", (7, -6)),
        ("RB8_crop640_K4_pack960_SniperNWD", "RB8 K4 crop640\n(cov 67.4%)", (7, -8)),
        ("RB8_crop640_K8_2xpack960_SniperNWD", "RB8 K8 crop640\n(cov 89.2%)", (7, -8)),
    ]
    for m, label, (dx, dy) in dota_rb:
        x = float(dota[m]["gflops"])
        y = 100.0 * float(dota[m]["tiny_ap50"])
        ax2.scatter(x, y, s=68, marker="o", color="#1B9E77", zorder=5,
                    label="Map-YOLO Route B (zero-shot)" if m == dota_rb[0][0] else None)
        ax2.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points",
                     fontsize=8.1, color="#0E6251", fontweight="bold")

    ax2.set_xlim(0, 118)
    ax2.set_ylim(4, 49)
    ax2.set_xlabel("Compute per image (GFLOPs)")
    ax2.set_ylabel("Tiny Vehicle AP50 (%)")
    ax2.set_title("(b) Zero-Shot Transfer on Native 2K-4K DOTA-v1.0 (57 imgs)")
    ax2.grid(alpha=0.3)
    ax2.legend(loc="lower right", fontsize=7.6, frameon=True)

    fig.suptitle("Map-YOLO Journal-Upgrade Verification: Multi-Seed Stability, SAHI/WBF Comparison & 2K-4K Cross-Dataset Transfer",
                 fontweight="bold", fontsize=10.3)
    fig.tight_layout()
    out = FINAL / "figures/journal_upgrade_comparison.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
