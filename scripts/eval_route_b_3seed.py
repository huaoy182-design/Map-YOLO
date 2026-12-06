"""Replay the five frozen Sniper-NWD routes across three training seeds."""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean, pstdev, stdev
from typing import Any

from benchmark_external_baselines import METRICS, OFFICIAL_GT, flatten_quality, load_official_gt, official_images
from run_route_b_final_benchmark import (
    DEFAULT_SNIPER,
    OFFICIAL,
    OUT,
    ROOT,
    ROUTES,
    SCENE_COUNTS,
    SPLIT_COUNTS,
    FinalPipeline,
    FinalQuality,
    _check_freeze_unchanged,
    _environment,
    _fusion_config,
    _sniper_provenance,
    _validate_freeze,
    _write_json,
    _write_table,
)
from stage4_common import read_json, sha256

from map_yolo.ctcf_fusion import FusionConfig


SEED_CHECKPOINTS = {
    42: DEFAULT_SNIPER,
    1337: DEFAULT_SNIPER.parents[2] / "T0_640_sniper_416_s1337/weights/last.pt",
    2026: DEFAULT_SNIPER.parents[2] / "T0_640_sniper_416_s2026/weights/last.pt",
}
SNIPER_ROUTES = tuple(method for method in ROUTES if method.sniper == "SniperNWD")
SEED_OUTPUT = OUT / "multiseed_official_val.json"
SUMMARY_OUTPUT = OUT / "multiseed_summary.csv"
SEED_METRICS = (*(f"{band}_{metric}" for band, metrics in METRICS.items() for metric in metrics),
                "recovered", "lost")


def aggregate_multiseed(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Summarize each route across seeds 42, 1337 and 2026 with both SD conventions."""
    by_method: dict[str, dict[int, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        method, seed = row["method"], row["seed"]
        if seed in by_method[method]:
            raise ValueError(f"Duplicate result for {method}, seed {seed}")
        by_method[method][seed] = row
    summary = []
    for method, results in by_method.items():
        if results.keys() != SEED_CHECKPOINTS.keys():
            raise ValueError(f"{method} must have exactly one result per seed: {tuple(SEED_CHECKPOINTS)}")
        entry = dict(method=method, n_seeds=len(results), std_ddof=1, std_population_ddof=0)
        for metric in SEED_METRICS:
            values = [results[seed][metric] for seed in SEED_CHECKPOINTS]
            entry[f"{metric}_mean"] = mean(values)
            entry[f"{metric}_std"] = stdev(values)
            entry[f"{metric}_std_population"] = pstdev(values)
        summary.append(entry)
    return summary


def _verify_seeds(settings: dict[str, Any], cohort: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Verify each checkpoint, recorded seed, initializer and exact frozen crop manifest."""
    hashes = settings["weights_sha256"]
    checkpoints = {}
    for seed, path in SEED_CHECKPOINTS.items():
        checksum = sha256(path)
        if seed == 42 and checksum != hashes["SniperNWD"]:
            raise ValueError(f"Seed 42 checkpoint must match the Route B freeze: {path}")
        training_path = path.parent.parent / "training_manifest.json"
        training = read_json(training_path)
        actual_seed = training["ultralytics_args"]["seed"]
        if type(actual_seed) is not int or actual_seed != seed:
            raise ValueError(f"Expected training seed {seed}, found {actual_seed!r} in {training_path}")
        _, provenance = _sniper_provenance(path, checksum, hashes["T0_640"])
        if provenance["prepare_manifest_sha256"] != cohort["prepare_manifest_sha256"]:
            raise ValueError(f"Seed {seed} did not use the frozen scene-disjoint crop manifest")
        checkpoints[seed] = dict(checkpoint=path.relative_to(ROOT).as_posix(),
                                 checkpoint_sha256=checksum, init_sha256=hashes["T0_640"], **provenance)
    return checkpoints


def _seed_row(seed: int, method: str, quality: dict[str, Any]) -> dict[str, Any]:
    return dict(seed=seed, method=method, **flatten_quality(quality),
                recovered=quality["recovered"], lost=quality["lost"])


def _reuse_seed_42(
    digest: str, annotations_digest: str, configs: dict[str, FusionConfig],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read frozen metrics after the seed 42 checkpoint has been verified."""
    recorded = read_json(OFFICIAL)
    if ((recorded["split"], recorded["images"], recorded["scenes"])
            != ("official_val", SPLIT_COUNTS["official_val"], SCENE_COUNTS["official_val"])
            or recorded["frozen_sha256"] != digest or recorded["annotations_sha256"] != annotations_digest):
        raise ValueError("Existing seed 42 result does not match the freeze and official annotations")
    rows = []
    for method in SNIPER_ROUTES:
        result = recorded["methods"][method.name]
        if result["method"] != asdict(method) or _fusion_config(result["fusion"]) != configs[method.name]:
            raise ValueError(f"Existing seed 42 result has different route settings: {method.name}")
        rows.append(_seed_row(42, method.name, result["quality"]))
    return rows, recorded["environment"]


def _evaluate_seed(
    seed: int, checkpoint: dict[str, Any], gt: dict[str, Any],
    settings: dict[str, Any], configs: dict[str, FusionConfig],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    seed_settings = dict(
        settings, weights=dict(settings["weights"], SniperNWD=checkpoint["checkpoint"]),
        weights_sha256=dict(settings["weights_sha256"], SniperNWD=checkpoint["checkpoint_sha256"]),
    )
    pipeline = FinalPipeline(seed_settings)
    scorer = FinalQuality(gt, seed_settings, pipeline.fusion)
    grouped: dict[str, dict] = defaultdict(dict)
    scouts: dict[str, dict] = defaultdict(dict)
    for index, (identity, pixels) in enumerate(official_images(gt), 1):
        frame = pipeline.frame(pixels, SNIPER_ROUTES)
        excluded = scorer.excluded_boxes(identity, frame)
        for method in SNIPER_ROUTES:
            fused = frame.fuse(method, configs[method.name])
            grouped[method.name].update(scorer.grouped(identity, fused, excluded))
        for name, rows in frame.scouts.items():
            scouts[name].update(scorer.grouped(identity, rows, excluded))
        if index % 25 == 0 or index == len(gt["images"]):
            print(f"Seed {seed}: inferred {index}/{len(gt['images'])} official_val images", flush=True)

    hits = {name: scorer.tiny_hits(groups) for name, groups in scouts.items()}
    rows = [_seed_row(seed, method.name, scorer.summary(grouped.pop(method.name), hits[method.scout]))
            for method in SNIPER_ROUTES]
    return rows, _environment(pipeline)


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    lock, digest, configs, cohort = _validate_freeze()
    settings = lock["settings"]
    checkpoints = _verify_seeds(settings, cohort)
    annotations_digest = sha256(OFFICIAL_GT)
    gt = load_official_gt(cohort)
    sniper_configs = {method.name: configs[method.name] for method in SNIPER_ROUTES}
    rows = []
    environments = {}
    for seed, checkpoint in checkpoints.items():
        if seed == 42 and OFFICIAL.is_file():
            seed_rows, environment = _reuse_seed_42(digest, annotations_digest, sniper_configs)
            checkpoint["result_source"] = OFFICIAL.relative_to(ROOT).as_posix()
        else:
            seed_rows, environment = _evaluate_seed(seed, checkpoint, gt, settings, sniper_configs)
            checkpoint["result_source"] = "inference"
        rows.extend(seed_rows)
        environments[seed] = environment

    summary = aggregate_multiseed(rows)
    _check_freeze_unchanged(lock, digest)
    for seed, checkpoint in checkpoints.items():
        path = SEED_CHECKPOINTS[seed]
        if (sha256(path) != checkpoint["checkpoint_sha256"]
                or sha256(path.parent.parent / "training_manifest.json") != checkpoint["training_manifest_sha256"]):
            raise ValueError(f"Seed {seed} checkpoint or manifest changed during evaluation")
    if sha256(OFFICIAL_GT) != annotations_digest:
        raise ValueError("Official annotations changed during evaluation")
    _write_json(SEED_OUTPUT, dict(
        split="official_val", images=len(gt["images"]), scenes=SCENE_COUNTS["official_val"],
        frozen_sha256=digest, annotations_sha256=annotations_digest,
        seeds=checkpoints, environments=environments, methods=[asdict(method) for method in SNIPER_ROUTES],
        fusion={name: asdict(config) for name, config in sniper_configs.items()},
        rows=rows, summary=summary,
    ))
    _write_table(SEED_OUTPUT.with_suffix(".csv"), rows)
    _write_table(SUMMARY_OUTPUT, summary)
    print(f"Wrote {SEED_OUTPUT}, its CSV, and {SUMMARY_OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
