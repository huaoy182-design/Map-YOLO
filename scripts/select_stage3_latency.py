"""按参数集的实测耗时冻结各方法预算，再关联独立验证集结果。"""

import argparse
import csv
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

from run_experiment import save_json, sha256


RANDOM_SEEDS = ("D7", "D19", "D42")
METRICS = {
    "tiny_ap50_95": "tiny_ap50_95",
    "tiny_ap50": "tiny_ap50",
    "tiny_recall": "tiny_recall",
    "tiny_recovered_fraction": "tiny_recovered_fraction",
    "overall_ap50_95": "overall_ap50_95",
    "overall_false_positives": "overall_false_positives",
    "mean_windows": "candidate_mean_windows",
    "crop_area_ratio": "candidate_mean_crop_area_ratio",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def expected_pairs(config):
    """全图与第二阶段原始裁剪只有固定预算，其余方法扫预先声明的预算。"""
    methods = config["methods"]
    budgets = config["budgets"]
    if len(methods) != len(set(methods)) or len(budgets) != len(set(budgets)):
        raise ValueError("冻结配置包含重复的方法或预算")
    seeds = set(methods) & set(RANDOM_SEEDS)
    if seeds and seeds != set(RANDOM_SEEDS):
        raise ValueError("随机裁剪组需同时保留种子 7、19、42")
    return {
        (method, budget)
        for method in methods
        for budget in ([0] if method in ("A", "B") else [24] if method == "EN" else budgets)
    }


def index_rows(rows):
    result = {}
    for row in rows:
        key = str(row["method"]), int(row["budget"])
        if key in result:
            raise ValueError(f"数据中方法与预算重复：{key}")
        result[key] = row
    return result


def number(value, *, required=False):
    if value is None or value == "":
        if required:
            raise ValueError("主指标或实测延迟缺失")
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"指标须为有限非负数：{value}")
    return parsed


def fold_measurements(metrics, timing, members, budget):
    """随机组按三个种子等权平均质量，以三者中最慢的中位数检验可用性。"""
    keys = [(member, budget) for member in members]
    latencies = [number(timing[key]["median_e2e_ms"], required=True) for key in keys]
    values = {}
    for field, source in METRICS.items():
        samples = [number(metrics[key].get(source), required=field == "tiny_ap50_95") for key in keys]
        if field in ("tiny_ap50_95", "tiny_ap50", "tiny_recall", "tiny_recovered_fraction",
                     "overall_ap50_95", "crop_area_ratio"):
            if any(value is not None and value > 1 for value in samples):
                raise ValueError(f"{field} 须为 0–1 的比例")
        values[field] = statistics.mean(samples) if all(value is not None for value in samples) else None
    return dict(median_e2e_ms=max(latencies), **values,
                member_median_e2e_ms=dict(zip(members, latencies)))


def select_settings(metrics, timing, config):
    """仅从参数集按小目标 AP 优先选预算，同分时选择较低延迟和较小预算。"""
    matrix = expected_pairs(config)
    for observed in (metrics, timing):
        if observed.keys() != matrix:
            raise ValueError(f"参数集尚不齐全，缺失 {sorted(matrix - observed.keys())}，"
                             f"额外 {sorted(observed.keys() - matrix)}")
    families = list(dict.fromkeys("D" if method in RANDOM_SEEDS else method for method in config["methods"]))
    candidates = {}
    for family in families:
        members = RANDOM_SEEDS if family == "D" else (family,)
        candidates[family] = [
            dict(method=family, budget=budget, members=list(members),
                 **{f"parameter_{key}": value for key, value in
                    fold_measurements(metrics, timing, members, budget).items()})
            for method, budget in sorted(matrix) if method == members[0]
        ]

    def rank(row):
        return (-row["parameter_tiny_ap50_95"], row["parameter_median_e2e_ms"],
                row["budget"], row["method"])

    rows = []
    for ceiling in config["timing"]["latency_ceilings_ms"]:
        if number(ceiling, required=True) <= 0:
            raise ValueError("延迟上限须为正")
        chosen = []
        for family in families:
            passing = [row for row in candidates[family] if row["parameter_median_e2e_ms"] <= ceiling]
            if passing:
                chosen.append(dict(min(passing, key=rank), ceiling_ms=ceiling,
                                   status="selected", parameter_winner=False))
            else:
                chosen.append(dict(method=family, ceiling_ms=ceiling, status="no_eligible",
                                   budget=None, members=[], parameter_winner=False))
        valid = [row for row in chosen if row["status"] == "selected"]
        if valid:
            min(valid, key=rank)["parameter_winner"] = True
        rows.extend(chosen)
    return rows


def join_settings(selected, metrics, timing):
    """沿用参数集已锁定的方法与预算，只补充官方验证集观测值。"""
    rows = []
    for row in selected:
        entry = dict(row)
        if row["status"] == "selected":
            budget, members = row["budget"], row["members"]
            values = fold_measurements(metrics, timing, members, budget)
            entry.update({f"official_{key}": value for key, value in values.items()})
            entry["official_meets_ceiling"] = values["median_e2e_ms"] <= row["ceiling_ms"]
        rows.append(entry)
    return rows


def load_split(run, split, cfg_hash, config):
    quality = run / f"evaluation-{split}.csv"
    quality_meta = run / f"evaluation-{split}.json"
    timing = run / split / "timing_summary.json"
    timing_meta = run / split / "timing_manifest.json"
    timing_raw = run / split / "timing.jsonl"
    meta = read_json(timing_meta)
    if (meta["status"] != "completed" or meta["config_sha256"] != cfg_hash
            or meta["raw_sha256"] != sha256(timing_raw)):
        raise ValueError(f"{split} 的实测计时尚未完成，或与冻结配置不一致")
    data = read_json(quality_meta)
    if data["annotation_fingerprint"]["config_sha256"] != cfg_hash:
        raise ValueError(f"{split} 的质量评价与冻结配置不同")
    with quality.open(encoding="utf-8-sig", newline="") as stream:
        quality_rows = index_rows(csv.DictReader(stream))
    timing_rows = index_rows(read_json(timing))
    expected_requests = config["timing"]["images_per_split"] * config["timing"]["repeats"]
    if (data["split"] != split or meta["split"] != split
            or data["evaluated_pairs"] != len(quality_rows)
            or meta["num_requests"] != sum(row["num_requests"] for row in timing_rows.values())
            or any(row["num_requests"] != expected_requests for row in timing_rows.values())):
        raise ValueError(f"{split} 的汇总条数与原始试验不同")
    sources = {str(path.relative_to(run).as_posix()): sha256(path)
               for path in (quality, quality_meta, timing, timing_meta, timing_raw)}
    return quality_rows, timing_rows, sources


def export_csv(path, rows):
    metrics_fields = ("median_e2e_ms", *METRICS, "member_median_e2e_ms")
    columns = ("method", "ceiling_ms", "status", "budget", "members", "parameter_winner",
               *(f"{split}_{metric}" for split in ("parameter", "official") for metric in metrics_fields),
               "official_meets_ceiling")
    part = path.with_suffix(".csv.partial")
    with part.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            serializable = {key: json.dumps(value, separators=(",", ":"))
                            if isinstance(value, (list, dict)) else value for key, value in row.items()}
            writer.writerow(serializable)
    part.replace(path)


def launch(run, join_official):
    cfg_path = run / "config.json"
    config, cfg_hash = read_json(cfg_path), sha256(cfg_path)
    if cfg_hash != read_json(run / "manifest.json")["config_sha256"]:
        raise ValueError("运行配置与原始指纹不同")
    frozen = run / "latency_selection.json"
    if join_official:
        selection = read_json(frozen)
        if cfg_hash != selection["config_sha256"]:
            raise ValueError("冻结选择与运行配置不同")
        for name, digest in selection["parameter_sha256"].items():
            if sha256(run / name) != digest:
                raise ValueError(f"冻结选择的参数数据已改变：{name}")
        metrics, timing, sources = load_split(run, "official_val", cfg_hash, config)
        rows = join_settings(selection["rows"], metrics, timing)
        save_json(run / "latency_official.json", dict(
            selection_sha256=sha256(frozen), official_sha256=sources, rows=rows))
        export_csv(run / "latency_official.csv", rows)
        return

    metrics, timing, sources = load_split(run, "parameters", cfg_hash, config)
    rows = select_settings(metrics, timing, config)
    if frozen.exists():
        existing = read_json(frozen)
        if (existing["config_sha256"], existing["parameter_sha256"], existing["rows"]) != (cfg_hash, sources, rows):
            raise ValueError("已有冻结结果，拒绝覆盖不同来源或选择")
    else:
        record = dict(schema_version=1, frozen_utc=datetime.now(timezone.utc).isoformat(),
                      config_sha256=cfg_hash, parameter_sha256=sources,
                      rules=dict(criterion="max parameter tiny AP50:95",
                                 timing_statistic="parameter median end-to-end ms",
                                 random_group="mean quality across seeds 7, 19, 42; max of their median times",
                                 tie_break="lower latency, lower budget, alphabetical method"), rows=rows)
        with frozen.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, ensure_ascii=False, indent=2, allow_nan=False)
    export_csv(run / "latency_selection.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--join-official", action="store_true", help="只为已冻结设置加上官方验证观测")
    args = parser.parse_args()
    launch(args.run, args.join_official)
