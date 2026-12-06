"""Plot Eager vs CUDA Graph FP16 latency comparison and CUDA Graph Pareto frontier."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "runs/route_b/final"

ORDER = [
    ("B0_T0_640@512", "Full 512"),
    ("B1_T0_640@640", "Full 640"),
    ("B2_T0_640@1280", "Full 1280"),
    ("RB7_p3_cluster_pack672_SniperNWD", "RB7 pack672"),
    ("RB6_p3_cluster_pack640_SniperNWD", "RB6 pack640"),
    ("RB8_p3_cluster_pack960_SniperNWD", "RB8 pack960"),
    ("seq_4x640", "seq 4x640"),
]

PARETO_OFFSETS = {
    "B0_T0_640@512": (7, -3),
    "B1_T0_640@640": (7, -3),
    "B2_T0_640@1280": (-52, 6),
    "RB6_p3_cluster_pack640_SniperNWD": (7, -10),
    "RB7_p3_cluster_pack672_SniperNWD": (7, 4),
    "RB8_p3_cluster_pack960_SniperNWD": (-18, -15),
}


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    eager = {r["method"]: r for r in load_rows(FINAL / "paired_timing.csv") if r["precision"] == "FP16"}
    cg = {r["method"]: r for r in load_rows(FINAL / "cudagraph_timing.csv") if r["precision"] == "FP16"}
    quality = {r["method"]: r for r in load_rows(FINAL / "official_val_summary.csv")}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), dpi=200)

    # Panel (a): Eager FP16 vs CUDA Graph FP16 grouped horizontal bars
    labels = [name for _, name in ORDER]
    y = np.arange(len(ORDER))
    h = 0.36
    eager_ms = [float(eager[m]["median_ms"]) for m, _ in ORDER]
    cg_ms = [float(cg[m]["median_ms"]) for m, _ in ORDER]

    ax1.barh(y - h / 2, eager_ms, height=h, color="#95A5A6", label="Eager PyTorch (FP16)")
    ax1.barh(y + h / 2, cg_ms, height=h, color="#1B9E77", label="CUDA Graph (FP16)")
    ax1.axvline(35.0, color="#C0392B", ls="--", lw=1.2, label="35 ms real-time budget")
    for idx, (e_val, c_val) in enumerate(zip(eager_ms, cg_ms)):
        ax1.text(c_val + 1.0, idx + h / 2, f"{c_val:.1f} ms ({e_val / c_val:.2f}x)",
                 va="center", fontsize=7.8, color="#0E6251", fontweight="bold")
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 102)
    ax1.set_xlabel("Median end-to-end latency with decode (ms)")
    ax1.set_title("(a) Eager vs CUDA Graph FP16 Latency")
    ax1.grid(axis="x", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=7.8, frameon=True)

    # Panel (b): Tiny Recall vs CUDA Graph FP16 Latency Pareto
    for method, name in ORDER[:-1]:
        x = float(cg[method]["median_ms"])
        rec = 100.0 * float(quality[method]["tiny_recall"])
        is_rb = method.startswith("RB")
        ax2.scatter(x, rec, s=64, marker="o" if is_rb else "s",
                    color="#1B9E77" if is_rb else "#34495E", zorder=3)
        dx, dy = PARETO_OFFSETS[method]
        ax2.annotate(name, (x, rec), xytext=(dx, dy), textcoords="offset points", fontsize=8.3)
    seq_x = float(cg["seq_4x640"]["median_ms"])
    ax2.axvline(seq_x, color="#C0392B", ls=":", lw=1.2)
    ax2.text(seq_x - 0.6, 14.5, f"seq 4x640 ({seq_x:.1f} ms)", color="#C0392B",
             fontsize=8, rotation=90, va="bottom", ha="right")
    ax2.axvline(35.0, color="#7F8C8D", ls="--", lw=1.0, alpha=0.7)
    ax2.set_xlim(6, 38)
    ax2.set_ylim(10, 49)
    ax2.set_xlabel("CUDA Graph FP16 median end-to-end latency (ms)")
    ax2.set_ylabel("Tiny Recall @0.25 (%)")
    ax2.set_title("(b) Tiny Recall vs CUDA Graph FP16 Latency")
    ax2.grid(alpha=0.3)

    fig.suptitle("Static CUDA Graph Deployment on RTX 5060 Laptop (30 paired official_val images, bit-exact 0.00 diff)",
                 fontweight="bold", fontsize=10.2)
    fig.tight_layout()
    out = FINAL / "figures/pareto_eager_vs_cudagraph.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(out)


if __name__ == "__main__":
    main()
