"""第四阶段图表：训练变体对比、训练曲线、后处理召回-误检曲线、环境鲁棒性、分辨率代价。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import OUT, read_json  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
FIG = OUT / "figures"
C = ["#2a6fdb", "#f08c2e", "#2a9d5c", "#c0392b", "#8e44ad", "#7f8c8d", "#16a085", "#d35400", "#34495e", "#b7950b"]


def variants(tags, splits=("parameters", "development"), name="variants"):
    data = {t: {s: read_json(OUT / "models" / t / f"evaluation-{s}-{t.split('@')[1]}.json") for s in splits}
            for t in tags}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    metrics = (("R+@10FP 常规及较大召回", lambda r: r["budgets"]["10"]["regular_plus"] if "10" in r["budgets"]
                else r["budgets"][10]["regular_plus"]),
               ("大目标召回 @0.25", lambda r: r["confs"]["0.25"]["groups"]["large"]["any"]["recall"]),
               ("每图 FP @0.25", lambda r: r["confs"]["0.25"]["fp_any"]["fp_per_image"]))
    width = 0.8 / len(splits)
    for k_ax, (ax, (title, fn)) in enumerate(zip(axes, metrics)):
        for i, s in enumerate(splits):
            ax.bar([k + i * width for k in range(len(tags))], [fn(data[t][s]) for t in tags], width,
                   label=s, color=C[i])
        ax.set_xticks([k + width * (len(splits) - 1) / 2 for k in range(len(tags))], tags, rotation=35, ha="right",
                      fontsize=8)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.3)
        if k_ax < 2:
            vals = [fn(data[t][s]) for t in tags for s in splits]
            ax.set_ylim(max(0, min(vals) - 0.08), min(1, max(vals) + 0.04))
    axes[0].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def curves(runs, name="training_curves"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for i, r in enumerate(runs):
        path = OUT / "training" / r / "results.csv"
        if not path.exists():
            continue
        rows = list(csv.DictReader(open(path, encoding="utf-8")))
        ep = [int(float(x["epoch"])) for x in rows]
        key = next(k for k in rows[0] if "mAP50(B)" in k)
        rec = next(k for k in rows[0] if "recall(B)" in k)
        axes[0].plot(ep, [float(x[key]) for x in rows], color=C[i % len(C)], label=r)
        axes[1].plot(ep, [float(x[rec]) for x in rows], color=C[i % len(C)], label=r)
    axes[0].set_title("训练监测集 mAP50（Ultralytics 口径）")
    axes[1].set_title("训练监测集 Recall（Ultralytics 口径）")
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def postprocess(run, split="parameters", name=None):
    s = read_json(Path(run) / "summary.json")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for i, (k, v) in enumerate(s.items()):
        if k.endswith(("max300", "max100", "max1000")) and not k.startswith("e2e"):
            continue
        c = v[split]["curve"]
        style = dict(color=plt.cm.tab10(i % 10), ls="--" if k.startswith("e2e") else "-", label=k)
        axes[0].plot([r["fp_per_image"] for r in c], [r["regular_plus"] for r in c], **style)
        axes[1].plot([r["fp_per_image"] for r in c], [r["large"] for r in c], **style)
    for ax, t in zip(axes, ("常规及较大目标（ref≥24）", "大目标（ref≥48）")):
        ax.set_xlim(0, 40)
        ax.set_xlabel("每图类别无关 FP")
        ax.set_ylabel("类别无关召回")
        ax.set_title(t)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / f"{name or 'postprocess'}.png", dpi=150)
    plt.close(fig)


def robustness(runs, split="parameters", conf="0.25", name="robustness", group="large"):
    kinds = ["clean", "lowlight", "shadow", "haze", "motion_blur", "noise", "low_contrast", "occlusion"]
    fig, ax = plt.subplots(figsize=(11, 4))
    width = 0.8 / len(runs)
    for i, (label, run) in enumerate(runs.items()):
        s = read_json(Path(run) / "summary.json")[split]
        ax.bar([k + i * width for k in range(len(kinds))], [s[k][conf][group] for k in kinds], width,
               label=label, color=C[i])
    ax.set_xticks([k + width * (len(runs) - 1) / 2 for k in range(len(kinds))], kinds)
    ax.set_ylabel(f"{group} 类别无关召回 @{conf}")
    ax.set_title(f"{split}：固定强度 0.8 的环境扰动")
    ax.set_ylim(0.3, 1.0)
    ax.legend(loc="lower center", ncol=len(runs), fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


def resolution_cost(run, timing, flops, name="resolution_cost", split="official_val"):
    ev = read_json(Path(run) / "evaluation.json")
    t = read_json(timing)
    fl = read_json(flops)
    res = [256, 320, 416, 512, 640, 960, 1280]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ms = [t[f"res{R}"]["summary"]["e2e_median_ms"] for R in res]
    for g, label, c in (("large", "大目标", C[2]), ("regular", "常规目标", C[1]),
                        ("small", "小目标", C[0]), ("tiny", "极小目标", C[5])):
        y = [ev[f"{split}-{R}"]["confs"]["0.25"]["groups"][g]["any"]["recall"] for R in res]
        axes[0].scatter(ms, y, color=c, label=label)
        for R, x, v in zip(res, ms, y):
            if g == "large":
                axes[0].annotate(str(R), (x, v), fontsize=7, xytext=(2, 4), textcoords="offset points")
    axes[0].set_xlabel("端到端中位时延 ms（单图，含读图）")
    axes[0].set_ylabel("类别无关召回 @0.25")
    axes[0].margins(x=0.1)
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].bar([str(R) for R in res], [fl[str(R)]["gflops_1360x765"] for R in res], color=C[0])
    axes[1].set_ylabel("GFLOPs（1360×765 原图）")
    axes[1].set_xlabel("输入分辨率")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what")
    p.add_argument("args", nargs="*")
    a = p.parse_args()
    if a.what == "variants":
        variants(a.args[1:], name=a.args[0])
    elif a.what == "curves":
        curves(a.args[1:], name=a.args[0])
    elif a.what == "postprocess":
        postprocess(a.args[0], name=a.args[1])
    elif a.what == "robustness":
        robustness(json.loads(a.args[0]), name=a.args[1], group=a.args[2] if len(a.args) > 2 else "large")
    elif a.what == "resolution_cost":
        resolution_cost(*a.args)
