"""由实验输出刷新结果表和 CSV，报告方法部分独立留存。"""

import argparse
import csv

from stage4_common import ROOT, read_json


def pct(x):
    return "—" if x is None else f"{x:.2%}"


def replace_results(name, body):
    path = ROOT / name
    text = path.read_text("utf-8").split("\n<!-- RESULTS_BEGIN -->\n", 1)[0]
    text = text.replace("<!-- SCALE_RESULTS -->", "").replace("<!-- MULTI_RESULTS -->", "")
    path.write_text(text.rstrip() + "\n\n<!-- RESULTS_BEGIN -->\n" + "\n".join(body) + "\n", "utf-8")


def export_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def scale_report():
    run = ROOT / "runs/specialization"
    rows = read_json(run / "confirm-evaluation.json")
    effects = read_json(run / "paired-effects.json")
    env = read_json(run / "environment-results.json")
    masks = read_json(run / "mask-effects.json")
    export = []
    body = ["| 模型 | 参考 ≥12 px 同类召回 | 该组精确率 / AP50:95 | 参考 <12 px 同类召回 | FP/图 | 最差扰动召回 |",
            "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        tag, c, a = r["tag"], r["official"], r["official_common_band"][1]
        worst, recall = min(((k, v["large_cls"]["recall"]) for k, v in env["models"][tag].items() if k != "clean"),
                            key=lambda k: k[1])
        row = dict(tag=tag, size=r["imgsz"], conf=c["conf"], recall=c["large_cls"]["recall"],
                   precision=a["precision"], ap50_95=a["ap50_95"], tiny_recall=c["small_cls"]["recall"],
                   fp_per_image=c["fp_per_image"], worst_condition=worst, worst_recall=recall)
        export.append(row)
        body.append(f'| {tag} | {pct(row["recall"])} | {pct(row["precision"])} / {pct(row["ap50_95"])} | '
                    f'{pct(row["tiny_recall"])} | {row["fp_per_image"]:.2f} | {pct(recall)}（{worst}） |')
    export_csv(run / "confirm-summary.csv", export)
    body.extend(("", f"干净组为 548 张官方验证图，环境组为同一批 {len(env['images'])} 张图的配对扰动。"
                     "工作点召回用全尺寸同类匹配，精确率和 AP 用 COCO 面积分组。"
                     "遮挡位置由离线评价程序构造，检测模型只接收图像。", "",
                 "| 输入 | 官方参考 ≥12 px 同类召回差 | 官方 95% 序列配对区间 | 开发同类召回差及区间 | 结构门槛 |",
                 "|---:|---:|---:|---:|---|"))
    for size, e in effects.items():
        low, high = e["ci95"]
        dev_low, dev_high = e["development"]["ci95"]
        passed = "通过" if e["passes_structure_gate"] else "未通过"
        body.append(f'| {size} | {e["difference"]*100:+.2f} 个百分点 | [{low*100:+.2f}, {high*100:+.2f}] | '
                    f'{e["development"]["difference"]*100:+.2f} [{dev_low*100:+.2f}, {dev_high*100:+.2f}] 个百分点 | {passed} |')
    body.extend(("", "区间来自同图同真值、2,000 次序列组重抽样。每臂只训练一个种子。损失加权同时改变目标与背景的相对梯度，召回变化无法单独归因为释放网络容量。", "",
                 "| 模型 | 实际 <24 px 召回 / AP | 实际 ≥24 px 召回 / 精确率 / AP | 参数量 | GFLOPs | 中位 / P90 ms | 显存峰值 MiB | 误遮盖 |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"))
    for r in rows:
        b, a = r["official_by_scale"][-2:]
        m = r["resources"]
        mis = masks[r["tag"]]["shrink0.1"]["tiny_mis_rate"]
        body.append(f'| {r["tag"]} | {pct(b["recall"])} / {pct(b["ap50_95"])} | '
                    f'{pct(a["recall"])} / {pct(a["precision"])} / {pct(a["ap50_95"])} | {m["params"]:,} | {m["gflops"]:.2f} | '
                    f'{m["e2e_median_ms"]:.2f} / {m["e2e_p90_ms"]:.2f} | {m["peak_allocated_mib"]:.2f} | {pct(mis)} |')
    body.extend(("", "实际尺寸组的 AP 均为 AP50:95。计算量按 1360×765 原图的有效网络输入测算。时延为 20 张固定图各测两轮并同步 CUDA。"
                     "掩码统一固定可靠阈值 0.35、内缩 10%，误遮盖是未获可靠匹配的极小目标至少一半被掩蔽。", ""))
    if (run / "paired-timing.json").exists():
        body.extend(("顺序测速中，同结构模型的端到端数值波动较大。复测使用相同图像，两组交替先后顺序，分别保留各自工作点，"
                     "单列有效模型前向时间。正文资源表保留原始独立加载测量。", "",
                     "| 模型 | 交替复测中位 / P90 ms | GPU 前向中位 ms |", "|---|---:|---:|"))
        for k, v in read_json(run / "paired-timing.json").items():
            body.append(f'| {k} | {v["median_ms"]:.2f} / {v["p90_ms"]:.2f} | {v["model_median_ms"]:.2f} |')
        body.append("\n[交替复测逐图数据](runs/specialization/paired-timing.json)\n")
    if (run / "p3-selection.json").exists():
        p = read_json(run / "p3-selection.json")
        m = read_json(run / "training/confirm" / p["tag"] / "training.json")["migrated_weights"]
        new = next(r for r in export if r["tag"] == p["tag"])
        old = next(r for r in export if r["tag"] == p["tag"].removesuffix("-p3"))
        body.append(f'P3 单变量消融只替换颈部第 16 层。复核 {m["unchanged_tensors"]} 个非替换张量一致，步长为 {m["strides"]}。'
                    f'同配方重训后，官方大目标同类召回变化 **{(new["recall"]-old["recall"])*100:+.2f} 个百分点**。'
                    "[独立结构配置](configs/scale_specialization_p3.json) · [开发集选择](runs/specialization/p3-selection.json)")
    else:
        body.append("独立开发集的结构门槛未通过，保留现有 P3/P4/P5。")
    body.extend(("", "![训练阈值和分组召回](runs/specialization/figures/threshold_screen.png)", "",
                 "![实际输入有效尺度和召回](runs/specialization/figures/recall_by_input_scale.png)", "",
                 "[正式结果 CSV](runs/specialization/confirm-summary.csv) · [逐图测速与最短边统计](runs/specialization/confirm-evaluation.json) · [环境评价](runs/specialization/environment-results.json) · [掩码评价](runs/specialization/mask-effects.json) · [训练权重与日志](runs/specialization/training/)"))
    replace_results("SCALE_SPECIALIZATION_REPORT.md", body)


def multires_report():
    run = ROOT / "runs/multiresolution"
    official = read_json(run / "detection-official_val.json")
    final, speed = official["methods"], read_json(run / "speed-official_val.json")
    base = final["base-0"]
    body = [f'正式数据包括 {official["images"]} 张图，含 {base["tiny"]["ground_truth_count"]:,} 个极小目标。'
            "常规组是 640 参考尺度 ≥24 px。下表的 FP 为相同工作点的同类误报。", "",
            "| 方案-窗口 | 极小覆盖 | 极小召回 | 极小 AP50:95 | 常规召回 / AP50:95 | 找回 / 丢失 | FP/图 | 中位 / P90 ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    flat = []
    for k, r in final.items():
        t = speed[k]
        fp = r["all"]["false_positives"] / official["images"]
        rec = f'{r["recovered"]:,} / {r["lost"]:,}' if "recovered" in r else "—"
        body.append(f'| {k} | {pct(r.get("coverage"))} | {pct(r["tiny"]["recall"])} | {pct(r["tiny"]["ap50_95"])} | '
                    f'{pct(r["regular"]["recall"])} / {pct(r["regular"]["ap50_95"])} | {rec} | {fp:.2f} | '
                    f'{t["median_e2e_ms"]:.2f} / {t["p90_e2e_ms"]:.2f} |')
        flat.append(dict(method=k, tiny_ap50_95=r["tiny"]["ap50_95"], tiny_recall=r["tiny"]["recall"],
                         normal_ap=r["regular"]["ap50_95"], normal_recall=r["regular"]["recall"], fp_per_image=fp,
                         coverage=r.get("coverage"), missed_coverage=r.get("missed_coverage"), recovered=r.get("recovered"),
                         lost=r.get("lost"), mean_area=r.get("mean_area"), mean_windows=r.get("mean_windows"),
                         mean_candidates=r.get("mean_candidates"), median_ms=t["median_e2e_ms"],
                         p90_ms=t["p90_e2e_ms"], peak_rss=t["peak_observed_rss_mib"], peak_gpu=t["peak_allocated_mib"]))
    export_csv(run / "detection-official_val.csv", flat)
    body.extend(("", "找回与丢失基于同一标注 ID。各预算实际按相同的 15 张图做两轮单图请求，间隔反向轮次，"
                     "读图前和结果返回后做 CUDA 同步。RSS 为每次请求结束的采样峰值。", "",
                 "| 四窗组 | 恰用 4 窗图数 | 平均候选单元 / 窗数 | 裁剪联合面积占比 | 基线漏检覆盖 | 背景 / 残差 / 池化均值 ms | 显存 / RSS MiB |",
                 "|---|---:|---:|---:|---:|---:|---:|"))
    for k in ("A1-4", "A2-4", "B-4", "C-4"):
        r, t = final[k], speed[k]
        u = t["stage_mean_ms"]
        body.append(f'| {k} | {r["actual_budget_images"]} | {r["mean_candidates"]:.1f} / {r["mean_windows"]:.2f} | '
                    f'{pct(r["mean_area"])} | {pct(r["missed_coverage"])} | {u["background_ms"]:.2f} / {u["residual_ms"]:.2f} / '
                    f'{u["pooling_ms"]:.2f} | {t["peak_allocated_mib"]:.2f} / {t["peak_observed_rss_mib"]:.2f} |')
    body.extend(("", "| 参数集时间上限 ms | 冻结方案 | 官方实测 ms | 官方极小 AP50:95 | 正式仍满足预算 |",
                 "|---:|---|---:|---:|---|"))
    time_choices = read_json(run / "frozen-time-choices.json")
    for cap, k in time_choices.items():
        if k is None:
            body.append(f"| {cap} | 无 | — | — | — |")
        else:
            t = speed[k]["median_e2e_ms"]
            body.append(f'| {cap} | {k} | {t:.2f} | {pct(final[k]["tiny"]["ap50_95"])} | {"是" if t <= int(cap) else "否"} |')
    by_branch = read_json(run / "frozen-time-by-branch.json")
    body.extend(("", "各架构在同一时间预算内独立选窗。单元格显示冻结窗口数、官方极小 AP 和官方实测时延。", "",
                 "| 时间预算 ms | A1 | A2 | B | C |", "|---:|---|---|---|---|"))
    for cap in time_choices:
        cells = []
        for tag in ("A1", "A2", "B", "C"):
            k = by_branch[tag][cap]
            if k is None:
                cells.append("—")
                continue
            measured = speed[k]["median_e2e_ms"]
            exceeded = "（超时）" if measured > int(cap) else ""
            cells.append(f'{k.split("-")[-1]} 窗 / {pct(final[k]["tiny"]["ap50_95"])} / {measured:.1f} ms{exceeded}')
        body.append("| " + " | ".join([cap, *cells]) + " |")
    best = max(final, key=lambda k: final[k]["tiny"]["ap50_95"])
    frontier = "、".join(read_json(run / "pareto-official_val.json"))
    body.extend(("", f'正式扫描的最高极小 AP50:95 是 **{pct(final[best]["tiny"]["ap50_95"])}**（{best}），'
                     f'全图参照为 **{pct(base["tiny"]["ap50_95"])}**。实测描述性 Pareto 前沿为 {frontier}。', "",
                 "![极小 AP 与时延 Pareto 前沿](runs/multiresolution/figures/tiny_ap_pareto.png)", "",
                 "案例全图以黄框显示裁剪，红框标出真值，放大处的绿框为工作点预测。", "",
                 "[补检成功](runs/multiresolution/cases/recovered.jpg) · [覆盖后仍漏检](runs/multiresolution/cases/covered_miss.jpg) · [案例原数据](runs/multiresolution/cases/cases.json)", "",
                 "[正式结果 CSV](runs/multiresolution/detection-official_val.csv) · [耗时、候选、原始预测](runs/multiresolution/) · [冻结时限选择](runs/multiresolution/frozen-time-choices.json)"))
    replace_results("MULTI_RESOLUTION_COMPARISON.md", body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("which", choices=("scale", "multires"))
    {"scale": scale_report, "multires": multires_report}[p.parse_args().which]()
