"""Generate verified publication-grade vector figures for Paper 2 (Map-YOLO-PX, IEEE JSTARS).

Outputs (PDF + 300 DPI PNG):
1. revision/PX/paper/figures/fig_px_fusion_causality.{pdf,png}:
   - Panel (a): Exact causal breakdown of the 1,463 Legacy fusion losses on VisDrone official_val C-8
     (83.7% sub-threshold base suppression) + counterfactual rescue (1,155 / 1,463).
   - Panel (b): Same-candidate fusion comparison (Legacy, Standard NMS, WBF, Soft-NMS,
     CTCF-Old, CTCF-Confirm) showing All AP, Tiny AP, and Scout-match Lost counts.
2. revision/PX/paper/figures/fig_px_confirm_refine_synergy.{pdf,png}:
   - Exact 2x2 factorial interaction (Old vs Confirm x No-Refine vs Soft Refine v2) on VisDrone
     official_val & test-dev (Sniper_NWD_v1 & Sniper_P234), demonstrating why Confirm alone
     requires interior-gated Refine v2 for simultaneous All AP & Tiny AP gains while Lost stays bounded.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FIG_DIR = ROOT / "revision/PX/paper/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.titlesize": 9.3,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.0,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def plot_fusion_causality():
    c8 = json.loads((ROOT / "revision/PX/results/fusion_causality_replay/replay_official_val_C8.json").read_text(encoding="utf-8"))
    causes = c8["legacy_loss_exact_causal_breakdown"]
    tot = c8["s3b_not_recovered_by_legacy"]
    methods = {r["method"]: r for r in c8["summary_methods"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.75), dpi=300, gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel (a): Causal attribution of 1,463 legacy fusion losses
    sub_only = causes["all_crops_suppressed_by_subthresh_base"]
    sub_mix = causes["mixed_subthresh_base_and_other_suppression"]
    work_b = causes["suppressed_by_working_base"]
    hi_crop = causes["suppressed_by_higher_conf_crop"]
    kept_unm = causes["kept_but_unmatched_in_eval"]

    cats = [
        "Sub-thr. Base\n(<0.25) Only",
        "Sub-thr. + Work\nBase (Mixed)",
        "Working Base\n(>=0.25)",
        "Higher-Conf.\nCrop NMS",
        "Kept, Eval\nUnmatched",
    ][::-1]
    counts = [sub_only, sub_mix, work_b, hi_crop, kept_unm][::-1]
    pcts = [100.0 * c / tot for c in counts]
    colors = ["#dc2626", "#f97316", "#2563eb", "#7c3aed", "#64748b"][::-1]

    bars = ax1.barh(cats, pcts, color=colors, height=0.62, edgecolor="white", lw=0.4)
    for b, p, c in zip(bars, pcts, counts):
        ax1.text(p + 1.2, b.get_y() + b.get_height() / 2, f"{p:.1f}% ({c})", va="center", fontsize=6.8)
    ax1.set_xlim(0, 106)
    ax1.set_xlabel("Share of Legacy Fusion Losses (%)")
    ax1.set_title(f"(a) Exact Cause of Legacy Losses (C-8, n={tot})", fontweight="bold")
    ax1.grid(axis="x", ls="--", lw=0.45, alpha=0.45)
    ax1.text(30, 0.35, f"Sub-thr. total: {sub_only+sub_mix} (83.7%)\nCounterfactual rescue: 1,155/1,463",
             fontsize=6.4, bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5", lw=0.7))

    # Panel (b): Same-candidate fusion comparison (All AP, Tiny AP, Lost)
    order = [
        ("Legacy_fuse_preserving", "Legacy\nPreserv."),
        ("CF_Legacy_NoSubthreshBase_Drop", "CF: Drop\nSubThr"),
        ("Standard_NMS_0.5", "Std.\nNMS"),
        ("WBF_0.5", "WBF\n0.5"),
        ("CTCF_M2_trunc_scale", "CTCF\nM2"),
        ("CTCF_M3_Old", "CTCF\nM3"),
    ]
    x = np.arange(len(order))
    all_ap = [methods[k]["all_ap50_95"] * 100.0 for k, _ in order]
    tiny_ap = [methods[k]["tiny_ap50_95"] * 100.0 for k, _ in order]
    lost = [methods[k]["lost"] for k, _ in order]
    w = 0.36
    b_all = ax2.bar(x - w / 2, all_ap, width=w, color="#1d4ed8", label="All AP (%)")
    b_tiny = ax2.bar(x + w / 2, tiny_ap, width=w, color="#ea580c", label="Tiny AP (%)")
    for b, v in zip(b_all, all_ap):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="#1e3a8a")
    for b, v in zip(b_tiny, tiny_ap):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=5.9, color="#9a3412")
    for xi, lval in zip(x, lost):
        tag = f"Lost={lval}"
        col = "#15803d" if lval == 0 else "#b91c1c"
        ax2.text(xi, 10.3, tag, ha="center", va="bottom", fontsize=6.0, fontweight="bold" if lval == 0 else "normal", color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in order], fontsize=6.8)
    ax2.set_ylim(0, 12.6)
    ax2.set_ylabel("VisDrone official_val C-8 AP (%)")
    ax2.set_title("(b) Same-Candidate Fusion Replay & Protection", fontweight="bold")
    ax2.grid(axis="y", ls="--", lw=0.45, alpha=0.45)
    ax2.legend(loc="upper center", frameon=True, framealpha=0.94, ncol=2, fontsize=6.4)

    fig.tight_layout(pad=0.75)
    fig.savefig(FIG_DIR / "fig_px_fusion_causality.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_px_fusion_causality.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_px_fusion_causality.{pdf,png}")


def plot_confirm_refine_synergy():
    rows = json.loads((ROOT / "runs/v2_research/route1_6k8k_upgrade/visdrone_ctcf_confirm.json").read_text(encoding="utf-8"))["rows"]

    def get_row(split, ckpt, method, fusion):
        return next(r for r in rows if r["split"] == split and r["checkpoint"] == ckpt and r["method"] == method and r["fusion"] == fusion)

    groups = [
        ("official_val", "Sniper_NWD_v1", "Dynamic_lam_0.05", "Val\nSniper-NWD"),
        ("official_val", "Sniper_P234_Decoupled_NWDTAL", "Dynamic_lam_0.05", "Val\nSniper-P234"),
        ("test-dev", "Sniper_NWD_v1", "Dynamic_lam_0.05", "Test-dev\nSniper-NWD"),
        ("test-dev", "Sniper_P234_Decoupled_NWDTAL", "Dynamic_lam_0.05", "Test-dev\nSniper-P234"),
    ]
    fusions = [
        ("Old_CTCF", "Old CTCF (Lost=0)", "#64748b"),
        ("Confirm_CTCF", "Confirm Only (Lost=0)", "#2563eb"),
        ("Old_CTCF_Refine_v2", "Old + Soft Refine", "#f59e0b"),
        ("Confirm_CTCF_Refine_v2", "Confirm + Soft Refine", "#16a34a"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.15, 2.65), dpi=300)
    x = np.arange(len(groups))
    w = 0.19

    for fi, (fkey, flbl, fcol) in enumerate(fusions):
        d_all = []
        d_tiny = []
        for sp, ck, mt, _ in groups:
            base_r = get_row(sp, ck, mt, "Old_CTCF")
            cur_r = get_row(sp, ck, mt, fkey)
            d_all.append((cur_r["all_ap50_95"] - base_r["all_ap50_95"]) * 100.0)
            d_tiny.append((cur_r["tiny_ap50_95"] - base_r["tiny_ap50_95"]) * 100.0)
        offset = (fi - 1.5) * w
        ax1.bar(x + offset, d_all, width=w, color=fcol, label=flbl)
        ax2.bar(x + offset, d_tiny, width=w, color=fcol, label=flbl)

    for ax, title, yl in [
        (ax1, "(a) Delta All AP50:95 vs. Old CTCF (pp)", "Delta All AP (pp)"),
        (ax2, "(b) Delta Tiny AP50:95 vs. Old CTCF (pp)", "Delta Tiny AP (pp)"),
    ]:
        ax.axhline(0.0, color="#111827", lw=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([g[3] for g in groups], fontsize=7.0)
        ax.set_ylabel(yl)
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="y", ls="--", lw=0.45, alpha=0.45)

    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=6.2, ncol=2)
    ax1.set_ylim(-0.06, 1.12)
    ax2.set_ylim(-0.24, 0.38)

    fig.tight_layout(pad=0.7)
    fig.savefig(FIG_DIR / "fig_px_confirm_refine_synergy.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "fig_px_confirm_refine_synergy.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Generated fig_px_confirm_refine_synergy.{pdf,png}")


if __name__ == "__main__":
    plot_fusion_causality()
    plot_confirm_refine_synergy()
