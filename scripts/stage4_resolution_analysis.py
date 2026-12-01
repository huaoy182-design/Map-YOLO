"""分辨率实验分析：分尺度召回、输入上有效尺寸的失效区间、最低可用分辨率（开发集规则）与图表。

事先确定的规则（只在开发集应用）：
- 失效区间：把各分辨率的目标按“网络输入上的等效边长”汇总，召回低于平台值（输入边长≥64 px 的召回）
  90% 时为“开始退化”，低于 50% 时为“失效”。
- 最低可用分辨率：在工作点 0.25 下，大目标（ref≥48）类别无关召回不低于全部分辨率最大值减 2 个百分点、
  且常规目标（24≤ref<48）不低于最大值减 5 个百分点的最小分辨率。
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import read_json, save_json  # noqa: E402

INPUT_EDGES = (0, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 90, 128, 181, 256, 10_000)


def load_objects(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def input_curve(objects, conf=0.25):
    rows = []
    for lo, hi in zip(INPUT_EDGES, INPUT_EDGES[1:]):
        sel = [o for o in objects if lo <= o["input_side"] < hi]
        hit = sum(1 for o in sel if o["conf_any"] is not None and o["conf_any"] >= conf)
        hitc = sum(1 for o in sel if o["conf_cls"] is not None and o["conf_cls"] >= conf)
        rows.append(dict(lo=lo, hi=hi, gt=len(sel), recall_any=hit / len(sel) if sel else None,
                         recall_cls=hitc / len(sel) if sel else None))
    return rows


def failure_interval(rows):
    plateau_rows = [r for r in rows if r["lo"] >= 64 and r["gt"]]
    hits = sum(r["recall_any"] * r["gt"] for r in plateau_rows)
    plateau = hits / sum(r["gt"] for r in plateau_rows)
    low = [r for r in rows if r["hi"] <= 64 and r["gt"] >= 30]
    degrade = next((r["hi"] for r in reversed(low) if r["recall_any"] < 0.9 * plateau), None)
    fail = next((r["hi"] for r in reversed(low) if r["recall_any"] < 0.5 * plateau), None)
    # 上端：输入边长超过 128 px 的超大目标召回（检查高分辨率下大目标是否反而退化）
    high = [r for r in rows if r["lo"] >= 128 and r["gt"]]
    big = sum(r["recall_any"] * r["gt"] for r in high) / max(1, sum(r["gt"] for r in high))
    return dict(plateau=plateau, degrade_below_input_px=degrade, fail_below_input_px=fail,
                above_128px_recall=big, above_128px_gt=sum(r["gt"] for r in high))


def main(a):
    run = Path(a.run)
    cfg = read_json(run / "config.json")
    ev = read_json(run / "evaluation.json")
    res = cfg["resolutions"]
    out = dict(rules=__doc__, per_split={})
    splits = [s for s in cfg["splits"] if all((run / f"objects-{s}-{R}.jsonl.gz").exists() for R in res)]
    cfg["splits"] = splits
    for split in splits:
        curves, pooled = {}, []
        for R in res:
            objs = load_objects(run / f"objects-{split}-{R}.jsonl.gz")
            curves[R] = input_curve(objs)
            pooled += objs
        g = {R: ev[f"{split}-{R}"]["confs"]["0.25"]["groups"] for R in res}
        large = {R: g[R]["large"]["any"]["recall"] for R in res}
        regular = {R: g[R]["regular"]["any"]["recall"] for R in res}
        ok = [R for R in res if large[R] >= max(large.values()) - 0.02 and regular[R] >= max(regular.values()) - 0.05]
        out["per_split"][split] = dict(input_curves=curves, pooled_input_curve=input_curve(pooled),
                                       failure=failure_interval(input_curve(pooled)),
                                       large_recall=large, regular_recall=regular,
                                       lowest_ok_resolution=min(ok) if ok else None)
        print(split, "failure", out["per_split"][split]["failure"], "lowest ok", min(ok) if ok else None)
    save_json(run / "resolution_analysis.json", out)
    if a.plots:
        plots(run, cfg, ev, out)


def plots(run, cfg, ev, analysis):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    res = cfg["resolutions"]
    colors = dict(tiny="#9aa5b1", small="#5b8def", regular="#f08c2e", large="#2a9d5c")
    labels = dict(tiny="极小 <12", small="小 12–24", regular="常规 24–48", large="大 ≥48")
    for split in cfg["splits"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for g in ("large", "regular", "small", "tiny"):
            y = [ev[f"{split}-{R}"]["confs"]["0.25"]["groups"][g]["any"]["recall"] for R in res]
            yc = [ev[f"{split}-{R}"]["confs"]["0.25"]["groups"][g]["cls"]["recall"] for R in res]
            axes[0].plot(res, y, "-o", color=colors[g], label=labels[g] + "（类别无关）")
            axes[0].plot(res, yc, "--", color=colors[g], alpha=0.6)
        axes[0].set_xscale("log", base=2)
        axes[0].set_xticks(res, [str(r) for r in res])
        axes[0].set_xlabel("输入分辨率（长边 px）")
        axes[0].set_ylabel("召回率 @conf 0.25")
        axes[0].set_title(f"{split}：按 640 参考尺度分组（实线类别无关，虚线同类）")
        axes[0].legend(fontsize=8)
        axes[0].grid(alpha=0.3)
        for R in res:
            rows = [r for r in analysis["per_split"][split]["input_curves"][R] if r["gt"] >= 20]
            axes[1].plot([np.sqrt(max(r["lo"], 1) * min(r["hi"], 400)) for r in rows],
                         [r["recall_any"] for r in rows], "-o", ms=3, label=f"{R}")
        axes[1].set_xscale("log", base=2)
        axes[1].set_xlabel("网络输入上的等效边长 px")
        axes[1].set_ylabel("类别无关召回 @0.25")
        axes[1].set_title("有效尺寸决定召回：各分辨率曲线")
        axes[1].legend(fontsize=7, ncol=2, title="输入")
        axes[1].grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(run / f"recall_vs_resolution-{split}.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run")
    p.add_argument("--plots", action="store_true")
    main(p.parse_args())
