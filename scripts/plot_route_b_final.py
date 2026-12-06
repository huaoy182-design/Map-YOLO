"""Plot frozen Route B official_val accuracy against paired FP32 latency and GFLOPs."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs/route_b/final"
TIMED = {"B0_T0_640@512": "Full 512", "B1_T0_640@640": "Full 640", "B2_T0_640@1280": "Full 1280",
         "RB6_p3_cluster_pack640_SniperNWD": "RB6 pack640", "RB7_p3_cluster_pack672_SniperNWD": "RB7 pack672",
         "RB8_p3_cluster_pack960_SniperNWD": "RB8 pack960"}
OFFSETS = {
    "median_ms": {
        "B0_T0_640@512": (6, -12),
        "B1_T0_640@640": (6, 4),
        "B2_T0_640@1280": (6, -3),
        "RB6_p3_cluster_pack640_SniperNWD": (6, -10),
        "RB7_p3_cluster_pack672_SniperNWD": (-62, 6),
        "RB8_p3_cluster_pack960_SniperNWD": (6, -3),
    },
    "gflops": {
        "B0_T0_640@512": (6, -10),
        "B1_T0_640@640": (6, 4),
        "B2_T0_640@1280": (-56, -2),
        "RB6_p3_cluster_pack640_SniperNWD": (6, -12),
        "RB7_p3_cluster_pack672_SniperNWD": (6, 5),
        "RB8_p3_cluster_pack960_SniperNWD": (6, -4),
    },
}


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    quality = {r["method"]: r for r in rows(FINAL / "official_val_summary.csv")}
    timing = {r["method"]: r for r in rows(FINAL / "paired_timing.csv") if r["precision"] == "FP32"}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=200)
    for ax, key, label in ((axes[0], "median_ms", "FP32 median end-to-end latency (ms)"),
                           (axes[1], "gflops", "GFLOPs per image")):
        for method, name in TIMED.items():
            x = float(timing[method][key])
            y = 100 * float(quality[method]["tiny_ap50_95"])
            route = method.startswith("RB")
            ax.scatter(x, y, s=58, marker="o" if route else "s", color="#1B9E77" if route else "#34495E", zorder=3)
            dx, dy = OFFSETS[key][method]
            ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8.5)
        seq = float(timing["seq_4x640"][key])
        ax.axvline(seq, color="#C0392B", ls=":", lw=1.2)
        ax.set_ylim(2.0, 12.2)
        ax.text(seq - (1.8 if key == "median_ms" else 0.7), 2.5, "sequential 4x640",
                color="#C0392B", fontsize=8, rotation=90, va="bottom", ha="right")
        ax.set_xlabel(label)
        ax.set_ylabel("Tiny AP50:95 (%)")
        ax.grid(alpha=0.3)
    axes[0].set_title("(a) Accuracy vs measured latency")
    axes[1].set_title("(b) Accuracy vs compute")
    fig.suptitle("Frozen Route B vs single-pass baselines on official_val (548 images, RTX 5060 Laptop)",
                 fontweight="bold", fontsize=10.5)
    fig.tight_layout()
    out = FINAL / "figures/pareto_official_val.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
