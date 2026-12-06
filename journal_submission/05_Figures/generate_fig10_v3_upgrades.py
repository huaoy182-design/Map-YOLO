"""Generate Fig 10: (a) 4K-8K Single-Pass VRAM/Latency/OOM Collapse vs Map-YOLO O(1) VRAM;
(b) Same-Backbone External Aerial Mechanism Benchmark on VisDrone official_val.
"""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
U1_CSV = ROOT / "runs/v3_journal_upgrades/u1_external_mechanisms/external_mechanisms_official_val.csv"
U2_CSV = ROOT / "runs/v3_journal_upgrades/u2_4k8k_stress/4k8k_vram_latency_oom_stress.csv"
FIG_DIR = ROOT / "journal_submission/05_Figures"
PAPER_FIG_DIR = ROOT / "journal_submission/06_Revised_Paper/figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.65,
    "grid.color": "#DDE3E6",
    "grid.linewidth": 0.5,
})


def load_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    u1 = {r["method"]: r for r in load_csv(U1_CSV)}
    u2 = load_csv(U2_CSV)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), dpi=300)

    # --- Panel (a): 4K-8K Single-Pass Peak VRAM & OOM Collapse vs Map-YOLO ---
    sp_ok = [r for r in u2 if r["regime"] == "SinglePass_FullRes" and r["status"] == "OK"]
    sp_oom = [r for r in u2 if r["regime"] == "SinglePass_FullRes" and r["status"] != "OK"]
    my_k4 = [r for r in u2 if r["regime"] == "MapYOLO_pack960_K4"]

    sides_ok = [int(r["input_side"]) / 1024.0 for r in sp_ok]
    vram_ok = [float(r["peak_alloc_mib"]) / 1024.0 for r in sp_ok]  # GiB
    ms_ok = [float(r["median_ms"]) for r in sp_ok]

    ax1.plot(sides_ok, vram_ok, "-o", color="#D55E00", lw=1.6, ms=4.5, label="Single-Pass Full-Res VRAM (GiB)")
    if sp_oom:
        oom_x = [int(r["input_side"]) / 1024.0 for r in sp_oom]
        oom_y = [float(r["total_vram_mib"]) / 1024.0 for r in sp_oom]
        ax1.scatter(oom_x, oom_y, marker="X", s=55, color="#B00020", zorder=5, label="Single-Pass CUDA OOM (>8 GiB)")
        ax1.annotate("8K OOM\n(7.5–8K)", xy=(oom_x[0], oom_y[0]), xytext=(6.45, 5.2),
                     fontsize=6.3, color="#B00020", fontweight="bold",
                     arrowprops=dict(arrowstyle="->", color="#B00020", lw=0.8))

    # Map-YOLO O(1) constant VRAM across 1K-8K
    my_x = [0.625, 1.25, 2.0, 4.0, 6.0, 8.0]
    my_vram = [62.52 / 1024.0] * len(my_x)
    ax1.plot(my_x, my_vram, "--s", color="#009E73", lw=1.6, ms=4.2,
             label="Map-YOLO pack960 K=4/8/12 (0.06 GiB, O(1))")
    ax1.axhline(8150.56 / 1024.0, color="#666666", ls=":", lw=0.9, label="8 GiB GPU VRAM Envelope")

    # Annotate 6K thrashing point and 8K OOM cleanly
    ax1.annotate("6K: 10.8 GiB\n(2,439 ms, 0.4 FPS)", xy=(6.0, vram_ok[-1]), xytext=(2.2, 9.6),
                 fontsize=6.3, color="#8C2D04",
                 arrowprops=dict(arrowstyle="->", color="#8C2D04", lw=0.75))

    ax1.set_title("(a) 4K–8K Single-Pass VRAM Collapse vs. Map-YOLO")
    ax1.set_xlabel("Input / Source Resolution Long Side (×1024 px)")
    ax1.set_ylabel("Peak Allocated GPU VRAM (GiB)")
    ax1.set_xlim(0.4, 8.4)
    ax1.set_ylim(-0.3, 12.2)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=2, frameon=False, fontsize=5.8)

    # --- Panel (b): Same-Backbone External Mechanisms Benchmark (official_val) ---
    labels = [
        "SAHI-4\n(Grid)",
        "DMNet\n(Dens.)",
        "ClusDet\n(Box)",
        "P3+IBS\n(F.-Det.)",
        "P3+CTCF\n(Ours)",
        "P3+Calib\n(129p)",
        "P3+NMS\n(Ours)",
    ]
    keys = [
        "SAHI_Grid4_CTCF",
        "DensityCC_DMNet_CTCF",
        "BoxCluster_ClusDet_CTCF",
        "P3_IBS_FocusDetect",
        "P3_Submodular_Ours_CTCF",
        "P3_CTCF_CalibNet",
        "P3_Submodular_Ours_NMS",
    ]
    tiny_ap = [float(u1[k]["tiny_ap50_95"]) * 100.0 for k in keys]
    tiny_rec = [float(u1[k]["tiny_recall"]) * 100.0 for k in keys]
    x = np.arange(len(labels))
    w = 0.36

    b1 = ax2.bar(x - w / 2, tiny_ap, width=w, color="#0072B2", edgecolor="#1B2631", lw=0.45, label="Tiny AP50:95 (%)")
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.spines["right"].set_linewidth(0.65)
    b2 = ax2_r.bar(x + w / 2, tiny_rec, width=w, color="#E69F00", edgecolor="#1B2631", lw=0.45, alpha=0.9,
                   label="Tiny Recall (%)")

    for rect, val in zip(b1, tiny_ap):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 0.25, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8)
    for rect, val in zip(b2, tiny_rec):
        ax2_r.text(rect.get_x() + rect.get_width() / 2, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=5.8,
                   color="#8A5A00")

    ax2.set_title("(b) Same-Backbone External Mechanism Controls (K=4)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=5.8)
    ax2.set_ylabel("Tiny AP50:95 (%)", color="#0072B2")
    ax2_r.set_ylabel("Tiny Recall (%)", color="#8A5A00")
    ax2.set_ylim(0, 14.5)
    ax2_r.set_ylim(0, 56.0)
    ax2.grid(axis="y", alpha=0.5)

    handles = [b1, b2]
    ax2.legend(handles, ["Tiny AP50:95 (%)", "Tiny Recall (%)"], loc="upper left", frameon=True, framealpha=0.92,
               fontsize=6.1)

    fig.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig10_4k8k_oom_and_external_cmp.{ext}"
        fig.savefig(out, bbox_inches="tight", dpi=300)
    shutil.copy2(FIG_DIR / "fig10_4k8k_oom_and_external_cmp.pdf",
                 PAPER_FIG_DIR / "fig10_4k8k_oom_and_external_cmp.pdf")
    print("Saved fig10_4k8k_oom_and_external_cmp.{pdf,png} and copied PDF to 06_Revised_Paper/figures/")


if __name__ == "__main__":
    main()
