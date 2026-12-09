"""Generate standalone publication-grade vector architecture figures for DS (TCSVT) and PX (JSTARS)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[3]
DS_FIG = ROOT / "revision/DS/paper/figures"
PX_FIG = ROOT / "revision/PX/paper/figures"
DS_FIG.mkdir(parents=True, exist_ok=True)
PX_FIG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def _box(ax, x, y, w, h, text, *, fc="#eff6ff", ec="#1d4ed8", lw=1.1, fs=8.0, bold_first=True):
    patch = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3,
    )
    ax.add_patch(patch)
    lines = text.split("\n")
    if bold_first and len(lines) > 1:
        ax.text(x + w / 2, y + h * 0.68, lines[0], ha="center", va="center", fontsize=fs, fontweight="bold", color="#0f172a", zorder=4)
        ax.text(x + w / 2, y + h * 0.30, "\n".join(lines[1:]), ha="center", va="center", fontsize=fs - 0.7, color="#334155", zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold_first else "normal", color="#0f172a", zorder=4)


def _arrow(ax, p1, p2, *, color="#334155", lw=1.15, rad=0.0, label=None, lpos=(0, 0), lfs=7.0):
    arr = FancyArrowPatch(
        p1, p2, arrowstyle="-|>,head_length=4.5,head_width=2.8",
        connectionstyle=f"arc3,rad={rad}", color=color, linewidth=lw, zorder=2,
    )
    ax.add_patch(arr)
    if label:
        ax.text(lpos[0], lpos[1], label, ha="center", va="center", fontsize=lfs, color="#1e293b",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), zorder=5)


def draw_ds_arch():
    fig, ax = plt.subplots(figsize=(7.2, 2.55), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 3.6)
    ax.axis("off")

    # Single static CUDA Graph dashed enclosure
    encl = FancyBboxPatch(
        (1.62, 0.16), 8.22, 3.22, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.0, linestyle="--", zorder=1,
    )
    ax.add_patch(encl)
    ax.text(9.72, 3.22, "Single Static CUDA Graph (Fixed Shape per Budget M)", ha="right", va="center",
            fontsize=7.4, fontweight="bold", color="#475569", zorder=4)

    # Nodes
    _box(ax, 0.08, 1.25, 1.32, 1.05, "Input Frame\nLetterbox\n768 x 1280", fc="#f1f5f9", ec="#475569", fs=7.8)
    _box(ax, 1.85, 1.98, 1.85, 0.98, "Global Stream\n0.5x (384 x 640)\nL00-L23 -> P4/P5/P6", fc="#eff6ff", ec="#1d4ed8", fs=7.6)
    _box(ax, 4.18, 1.98, 1.78, 0.98, "3x5 TileGate\nDensity Ranking\nTop-M Indices", fc="#fff7ed", ec="#ea580c", fs=7.6)
    _box(ax, 4.18, 0.36, 1.78, 0.96, "Halo Gather\nM x (256+32)^2\n288 x 288 Tiles", fc="#f0fdf4", ec="#15803d", fs=7.6)
    _box(ax, 6.38, 0.36, 1.78, 0.96, "Shared L00-L19\nSparse P3 / P4\nInterior Crop", fc="#f0fdf4", ec="#15803d", fs=7.6)
    _box(ax, 6.38, 1.98, 1.78, 0.98, "Disjoint Mask\nDrop Global P4\nin Selected Tiles", fc="#eff6ff", ec="#1d4ed8", fs=7.6)
    _box(ax, 8.48, 1.18, 1.24, 1.08, "Frame Decode\nUnified P3-P6\n+ Class NMS", fc="#f1f5f9", ec="#475569", fs=7.6)

    # Connections
    _arrow(ax, (1.40, 1.92), (1.85, 2.42))
    _arrow(ax, (1.40, 1.55), (4.18, 0.84), rad=0.14, label="Full-res pixels", lpos=(2.72, 0.96))
    _arrow(ax, (3.70, 2.47), (4.18, 2.47), label="P4", lpos=(3.94, 2.66))
    _arrow(ax, (5.07, 1.98), (5.07, 1.32), label="Top-M IDs", lpos=(5.07, 1.65))
    _arrow(ax, (5.96, 0.84), (6.38, 0.84))
    _arrow(ax, (5.96, 2.47), (6.38, 2.47), label="Mask", lpos=(6.17, 2.66))
    _arrow(ax, (2.78, 2.96), (7.27, 2.96), rad=-0.13, label="Global P4/P5/P6", lpos=(5.05, 3.22))
    _arrow(ax, (8.16, 2.42), (8.48, 1.90))
    _arrow(ax, (8.16, 0.88), (8.48, 1.48))

    fig.tight_layout(pad=0.15)
    fig.savefig(DS_FIG / "fig_ds_arch.pdf", bbox_inches="tight")
    fig.savefig(DS_FIG / "fig_ds_arch.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_ds_arch.{pdf,png}")


def draw_px_arch():
    fig, ax = plt.subplots(figsize=(7.2, 2.25), dpi=300)
    ax.set_xlim(0, 10.0)
    ax.set_ylim(0, 3.1)
    ax.axis("off")

    # Bounded VRAM dashed zone around GPU stages
    encl = FancyBboxPatch(
        (1.62, 0.80), 6.26, 2.15, boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="#f8fafc", edgecolor="#64748b", linewidth=1.0, linestyle="--", zorder=1,
    )
    ax.add_patch(encl)
    ax.text(7.78, 2.79, "Size-Independent Peak VRAM Ceiling (Fixed Static CUDA Graphs)", ha="right", va="center",
            fontsize=7.3, fontweight="bold", color="#475569", zorder=4)

    _box(ax, 0.08, 1.20, 1.32, 1.15, "Large Aerial\nImage (H x W)\n2K-13K Host", fc="#f1f5f9", ec="#475569", fs=7.6)
    _box(ax, 1.80, 1.20, 1.75, 1.15, "Scout Pass\nGlobal / 2x2 Hier.\nBoxes + P3 Prior", fc="#eff6ff", ec="#1d4ed8", fs=7.5)
    _box(ax, 3.88, 1.20, 1.82, 1.15, "Window Selector\nSubmodular Greedy\n+ Dyn. Utility Gate", fc="#fff7ed", ec="#ea580c", fs=7.5)
    _box(ax, 6.02, 1.20, 1.70, 1.15, "2x2 Static Canvas\nReusable 960^2\nSniper Graph", fc="#f0fdf4", ec="#15803d", fs=7.5)
    _box(ax, 8.08, 1.20, 1.84, 1.15, "Protected CTCF\nCalibrate + Taper\nConfirm & Soft Ref.", fc="#faf5ff", ec="#7c3aed", fs=7.5)

    _arrow(ax, (1.40, 1.78), (1.80, 1.78))
    _arrow(ax, (3.55, 1.78), (3.88, 1.78))
    _arrow(ax, (5.70, 1.78), (6.02, 1.78))
    _arrow(ax, (7.72, 1.78), (8.08, 1.78))

    # Bypass arrow for Scout boxes to Protected CTCF
    ax.plot([2.68, 2.68, 9.00, 9.00], [1.20, 0.34, 0.34, 1.12], color="#1d4ed8", lw=1.15, zorder=2)
    _arrow(ax, (9.00, 0.95), (9.00, 1.20), color="#1d4ed8", lw=1.15)
    ax.text(5.84, 0.34, "Protected Working Scout Boxes (>=0.25) & Subthreshold Candidates in Source Coordinates",
            ha="center", va="center", fontsize=7.0, color="#1e3a8a",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#bfdbfe", lw=0.7), zorder=5)

    fig.tight_layout(pad=0.15)
    fig.savefig(PX_FIG / "fig_px_arch.pdf", bbox_inches="tight")
    fig.savefig(PX_FIG / "fig_px_arch.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_px_arch.{pdf,png}")


if __name__ == "__main__":
    draw_ds_arch()
    draw_px_arch()
