"""复核 Oracle 原始日志并导出配对召回表、置信区间与科研图。"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

from run_experiment import save_json, sha256
from map_yolo.oracle_summary import summarize_oracle


def export_rows(summary, path):
    """展开嵌套记录，每行对应一个尺度范围、一种裁剪边长和一个分数口径。"""
    rows = []
    for stratum in (summary["all"], summary["tiny"], summary["tiny_inclusive"], *summary["bins"]):
        for side in stratum["sides"]:
            for score, conf in (("work", summary["work_conf"]), ("low", summary["low_conf"])):
                stats = side[score]
                rows.append(dict(
                    scope=stratum["key"], lower_px=stratum["lower_px"], upper_px=stratum["upper_px"],
                    target_count=stratum["target_count"], image_count=stratum["image_count"],
                    sparse_image_clusters=stratum["sparse_image_clusters"], side_px=side["side_px"],
                    score_scope=score, score_threshold=conf,
                    **{key: value for key, value in stats.items() if key != "ci95"},
                    ci95_low=stats["ci95"][0], ci95_high=stats["ci95"][1], **side["diagnostics"],
                ))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _percent(values):
    return np.asarray([np.nan if value is None else 100 * value for value in values])


def draw_gain(summary, path):
    """分别展示小目标召回、配对提升与各尺度桶，不将空桶画成零。"""
    tiny = summary["tiny"]
    sides = [row["side_px"] for row in tiny["sides"]]
    figure = plt.figure(figsize=(12, 8.3), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 1.12))
    recall = figure.add_subplot(grid[0, 0])
    effect = figure.add_subplot(grid[0, 1])
    heatmap = figure.add_subplot(grid[1, :])
    for score, color, label in (
        ("work", "#186384", f"confidence > {summary['work_conf']:g}"),
        ("low", "#bd672e", f"confidence > {summary['low_conf']:g}"),
    ):
        metrics = [row[score] for row in tiny["sides"]]
        recall.plot(sides, _percent(stat["crop_recall"] for stat in metrics), "o-", color=color, label=label)
        baseline = metrics[0]["baseline_recall"]
        if baseline is not None:
            recall.axhline(100 * baseline, ls="--", color=color, alpha=0.72)
    recall.set_title(f"Tiny targets · <{summary['tiny_threshold_px']:g} px · n={tiny['target_count']}", loc="left")
    recall.set_ylabel("Same-class recall (%)")
    recall.set_xlabel("Crop side on original image (px)")
    recall.set_xticks(sides)
    recall.legend(frameon=False, loc="best")
    recall.text(0.03, 0.10, "Dashed: full-image baselines", transform=recall.transAxes, va="bottom")

    for stratum, color, label in ((tiny, "#186384", "Tiny targets"), (summary["all"], "#67926b", "All sampled targets")):
        metrics = [row["work"] for row in stratum["sides"]]
        delta = _percent(stat["paired_recall_difference"] for stat in metrics)
        lower = _percent(stat["ci95"][0] for stat in metrics)
        upper = _percent(stat["ci95"][1] for stat in metrics)
        effect.plot(sides, delta, "o-", color=color, label=label)
        effect.fill_between(sides, lower, upper, color=color, alpha=0.17)
    effect.axhline(0, color="#707070", lw=1)
    effect.set_title("Paired recall gain at the operating point", loc="left")
    effect.set_ylabel("Crop − full (percentage points)")
    effect.set_xlabel("Crop side on original image (px)")
    effect.set_xticks(sides)
    effect.legend(frameon=False, loc="best")
    effect.text(0.98, 0.04, "Shaded: 95% image-cluster bootstrap intervals",
                transform=effect.transAxes, ha="right", va="bottom", fontsize=9)
    for axis in (recall, effect):
        axis.grid(axis="y", alpha=0.23)

    bins = summary["bins"]
    values = np.array([_percent(row["work"]["paired_recall_difference"] for row in entry["sides"]) for entry in bins])
    finite = values[np.isfinite(values)]
    bound = max(1, float(np.max(np.abs(finite)))) if finite.size else 1
    image = heatmap.imshow(values, aspect="auto", cmap="RdBu", norm=TwoSlopeNorm(vmin=-bound, vcenter=0, vmax=bound))
    for row, col in np.ndindex(values.shape):
        value = values[row, col]
        label = f"{value:+.1f}" if np.isfinite(value) else "–"
        color = "white" if np.isfinite(value) and abs(value) > 0.58 * bound else "#252525"
        heatmap.text(col, row, label, ha="center", va="center", color=color, fontsize=9.5)
    heatmap.set_xticks(range(len(sides)), [str(side) for side in sides])
    labels = [
        f"{entry['lower_px']}–{entry['upper_px']} · n={entry['target_count']}"
        if entry["upper_px"] is not None else f"≥{entry['lower_px']} · n={entry['target_count']}"
        for entry in bins
    ]
    heatmap.set_yticks(range(len(bins)), labels)
    heatmap.set_xlabel("Crop side on original image (px)")
    heatmap.set_ylabel("Effective size in 640 input (px)")
    heatmap.set_title("Gain by original full-image effective size · operating point", loc="left")
    figure.colorbar(image, ax=heatmap, label="Paired recall gain (percentage points)")
    figure.suptitle("VisDrone target-centred crop diagnostic", fontsize=15)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def launch(source, out, resamples, seed):
    """仅对已完成并通过 SHA-256 核对的推理记录生成图表。"""
    run = source if source.is_dir() else source.parent
    source = run / "oracle_targets.jsonl" if source.is_dir() else source
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    raw_hash = sha256(source)
    if (manifest["status"] != "completed" or manifest["sha256_results"] != raw_hash
            or manifest["sha256_config"] != sha256(run / "config.json")):
        raise ValueError("Oracle 运行尚未完成，或原始预测与配置的 SHA-256 不一致")
    with source.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != manifest["target_count"] or sum(len(row["crops"]) for row in rows) != manifest["crop_count"]:
        raise ValueError("Oracle 目标条数或裁剪计数与清单不一致")
    summary = summarize_oracle(
        rows, cfg["crop_sides"], iou_threshold=cfg["match_iou"], work_conf=cfg["operating_conf"],
        low_conf=cfg["ap_conf"], tiny_px=cfg["tiny_threshold"], resamples=resamples, seed=seed,
    )
    summary.update(source=source.as_posix(), sha256_results=raw_hash, weight_sha256=manifest["weight_sha256"])
    destination = out or run
    destination.mkdir(parents=True, exist_ok=True)
    save_json(destination / "oracle_summary.json", summary)
    export_rows(summary, destination / "oracle_summary.csv")
    draw_gain(summary, destination / "oracle_gain_by_side.png")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="已完成的 Oracle 运行目录或其 JSONL")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--resamples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    output = launch(args.source, args.out, args.resamples, args.seed)
    for row in output["tiny"]["sides"]:
        point = row["work"]
        print(f"裁剪 {row['side_px']} px，小目标新增 {point['new_matches']}，丢失 {point['lost_matches']}")
