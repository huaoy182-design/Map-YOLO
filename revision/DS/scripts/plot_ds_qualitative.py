"""Render three audit-backed official_val examples for DS-Rank M=5.

Run with --device cuda:0. Add --dense-1024 to include its counts in the JSON.
The figure compares Dense 992 with Map-YOLO-DS at the audit working point.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

DS = Path(__file__).resolve().parents[1]
ROOT = DS.parents[1]
AUDIT = DS / "results/bottleneck_audit/per_gt_official_val_M5.csv"
DS_WEIGHTS = ROOT / "runs/v3_dual_scale/dual_scale_rank_e35_s42/last.pt"
DENSE_992 = DS / "runs/dense_992_static_e35_s42/last.pt"
DENSE_1024 = DS / "runs/dense_1024_static_e35_s42/last.pt"
FIGURE = DS / "paper/figures/fig_ds_qualitative"
METADATA = DS / "results/qualitative/qualitative_scenes.json"
CONF, IOU, RAW_FLOOR = 0.25, 0.50, 0.01
BUDGET = 5
FAILURES = {"low_score_same_cls": "Low score", "wrong_class_at_iou50": "Wrong class"}
COLORS = dict(selected="#38eaff", focus="#ffcf58", shared="#70f279", recovered="#ff61e8",
              dense="#ffaf56", missed="#ff5455", raw="#82ddff")


def gt_box(ann):
    x, y, w, h = ann["bbox"]
    return (x, y, x + w, y + h)


def prepare(pixels, canvas, device):
    import torch
    from map_yolo.fovea_p2_train import letterbox

    boxed, gain, pad, _ = letterbox(pixels, canvas)
    gains = tuple(round(side * gain) / side for side in pixels.shape[:2])
    tensor = torch.from_numpy(boxed).to(device).permute(2, 0, 1).unsqueeze(0).flip(1).float().div_(255)
    return tensor, gains, pad


def audit_candidates(decoded, shape, gains, pad):
    """Recreate the audit's pre-NMS top-class candidates in original pixels."""
    raw = decoded[0].cpu().numpy()
    scores = raw[4:].max(axis=0)
    keep = scores >= RAW_FLOOR
    cx, cy, w, h = raw[:4, keep]
    sy, sx = gains
    left, top = pad
    height, width = shape
    boxes = np.column_stack((np.clip((cx - 0.5 * w - left) / sx, 0, width),
                             np.clip((cy - 0.5 * h - top) / sy, 0, height),
                             np.clip((cx + 0.5 * w - left) / sx, 0, width),
                             np.clip((cy + 0.5 * h - top) / sy, 0, height)))
    return boxes, scores[keep], raw[4:, keep].argmax(axis=0), np.flatnonzero(keep)


def failure_evidence(ann, row, candidates, global_count):
    from diagnose_ds_bottleneck import box_iou_matrix

    boxes, scores, classes, indices = candidates
    truth = gt_box(ann)
    ious = box_iou_matrix(np.asarray([truth]), boxes)[0]
    same = classes == ann["category_id"] - 1
    high_iou = ious >= IOU
    same_hits = np.flatnonzero(same & high_iou)
    mode = row["failure_mode"]
    if mode == "low_score_same_cls" and same_hits.size:
        index = max(same_hits, key=lambda i: (scores[i], ious[i]))
        if scores[index] >= CONF or abs(float(scores[index]) - float(row["best_raw_same_score"])) > 0.001:
            return None
    elif mode == "wrong_class_at_iou50" and high_iou.any() and not same_hits.size:
        index = max(np.flatnonzero(high_iou), key=lambda i: (ious[i], scores[i]))
        if abs(float(ious[index]) - float(row["best_raw_any_iou"])) > 0.01:
            return None
    else:
        return None
    return dict(mode=mode, gt_id=ann["id"], gt_category_id=ann["category_id"], gt_xyxy=truth,
                predicted_category_id=int(classes[index]) + 1, predicted_xyxy=boxes[index].tolist(),
                iou=float(ious[index]), confidence=float(scores[index]),
                branch="Sparse" if indices[index] >= global_count else "Global")


def tile_bounds(tile, shape, gains, pad):
    from map_yolo.dual_scale_sparse import TILE_COLUMNS, TILE_PX

    row, col = divmod(tile, TILE_COLUMNS)
    sy, sx = gains
    left, top = pad
    height, width = shape
    return (max(0, (col * TILE_PX - left) / sx), max(0, (row * TILE_PX - top) / sy),
            min(width, ((col + 1) * TILE_PX - left) / sx), min(height, ((row + 1) * TILE_PX - top) / sy))


def inside(box, bounds):
    return all(bounds[i] <= box[i] for i in (0, 1)) and all(box[i] <= bounds[i] for i in (2, 3))


def detail_bounds(case, tile):
    a, b = case["gt_xyxy"], case["predicted_xyxy"]
    x0, y0, x1, y1 = min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])
    radius = 0.9 * max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (max(tile[0], cx - radius), max(tile[1], cy - radius),
            min(tile[2], cx + radius), min(tile[3], cy + radius))


def working_rows(scorer, identity, shape, detections):
    from run_route_b_final_benchmark import FrameCache

    excluded = scorer.excluded_boxes(identity, FrameCache(shape, {"model": detections}, {}, {}, {}))
    return [d for d in detections if d["confidence"] >= CONF and tuple(d["xyxy"]) not in excluded]


def counts(annotations, detections):
    from diagnose_ds_bottleneck import one_to_one_match_image

    matched = one_to_one_match_image(annotations, detections, conf_thr=CONF, iou_thr=IOU)
    return dict(TP=len(matched), FN=len(annotations) - len(matched), FP=len(detections) - len(matched))


def candidate_pool(scorer, audit, images):
    """Prioritize concentration of tiny GT and keep class distributions for scene diversity."""
    pool = []
    for identity, anns in scorer.tiny.items():
        rows = [audit[a["id"]] for a in anns]
        if any(int(r["image_id"]) != identity or r["scene_id"] != images[identity]["scene_id"]
               or int(r["category_id"]) != a["category_id"] for a, r in zip(anns, rows)):
            raise ValueError(f"Audit and frozen annotations disagree for image {identity}")
        hits = sum(r["tile_selected"] for r in rows)
        coverage = hits / len(rows)
        failures = {r["failure_mode"] for r in rows if r["tile_selected"] and not r["matched_final"]}
        if hits >= 5 and coverage >= 0.65 and failures.intersection(FAILURES):
            classes = Counter(a["category_id"] for a in anns)
            mix = {cls: n / len(rows) for cls, n in classes.items()}
            pool.append(dict(image=images[identity], mix=mix, coverage=coverage, hits=hits,
                             both_modes=FAILURES.keys() <= failures))
    return pool


def priority(candidate, chosen):
    mix = candidate["mix"]
    distance = min((sum(abs(mix.get(c, 0) - other["mix"].get(c, 0))
                        for c in mix.keys() | other["mix"].keys()) / 2 for other in chosen), default=0)
    return (candidate["coverage"] + 0.20 * math.log1p(candidate["hits"]) + 0.75 * distance
            + 0.12 * candidate["both_modes"], -candidate["image"]["id"])


def compare(candidate, gt, scorer, audit, ds, dense_models, settings, device):
    from benchmark_controlled_fusion_and_testdev import _decode
    from diagnose_ds_bottleneck import one_to_one_match_image, tile_and_edge_distance
    from eval_route3_fovea_p2 import postprocess
    from map_yolo.dual_scale_sparse import INPUT_SHAPE
    from run_route_b_final_benchmark import _rows

    im = candidate["image"]
    identity = im["id"]
    pixels = _decode(gt, im)
    shape = pixels.shape[:2]
    tiny = scorer.tiny[identity]
    predict, max_det = settings["predict"], scorer.fusion.max_det
    tensor, gains, pad = prepare(pixels, INPUT_SHAPE, device)
    out = ds(tensor, return_raw=True)
    selected = sorted(out.tile_indices[0].tolist())
    logits = out.tile_logits[0].cpu().tolist()
    raw = ds.decode(out)
    candidates = audit_candidates(raw, shape, gains, pad)
    ds_rows = _rows(postprocess(raw, shape, gains, pad, predict, max_det))
    audit_matches = one_to_one_match_image(tiny, ds_rows, conf_thr=CONF, iou_thr=IOU)
    ds_work = working_rows(scorer, identity, shape, ds_rows)
    ds_hits = one_to_one_match_image(tiny, ds_work, conf_thr=CONF, iou_thr=IOU)

    models = {"Map-YOLO-DS (M=5)": ds_work}
    for name, (model, canvas) in dense_models.items():
        dense_input, dense_gains, dense_pad = prepare(pixels, canvas, device)
        detections = _rows(postprocess(model(dense_input), shape, dense_gains, dense_pad, predict, max_det))
        models[name] = working_rows(scorer, identity, shape, detections)
    dense_hits = one_to_one_match_image(tiny, models["Dense 992"], conf_thr=CONF, iou_thr=IOU)

    tiles = {tile: tile_bounds(tile, shape, gains, pad) for tile in selected}
    evidence = defaultdict(dict)
    recovered = defaultdict(list)
    target_tiles = {}
    for ann in tiny:
        aid = ann["id"]
        row = audit[aid]
        tile, edge = tile_and_edge_distance(ann["bbox"], gains, pad)
        target_tiles[aid] = tile
        if tile != int(row["tile_id"]) or (tile in tiles) != bool(row["tile_selected"]):
            return None  # This frame no longer reproduces the archived gate decision.
        if tile not in tiles:
            continue
        if aid in ds_hits and aid not in dense_hits and row["matched_final"]:
            recovered[tile].append(aid)
        mode = row["failure_mode"]
        if row["matched_final"] or aid in audit_matches or mode not in FAILURES:
            continue
        item = failure_evidence(ann, row, candidates, ds.global_anchors.shape[0])
        if item and inside(item["gt_xyxy"], tiles[tile]) and inside(item["predicted_xyxy"], tiles[tile]):
            item["crop_xyxy"] = detail_bounds(item, tiles[tile])
            previous = evidence[tile].get(mode)
            if previous is None or (item["branch"] == "Sparse", item["iou"], edge) > previous[0]:
                evidence[tile][mode] = ((item["branch"] == "Sparse", item["iou"], edge), item)

    eligible_tiles = recovered.keys() & evidence.keys()
    if not eligible_tiles:
        return None
    focus = max(eligible_tiles, key=lambda t: (len(evidence[t]), len(recovered[t]), logits[t], -t))
    examples = [evidence[focus][mode][1] for mode in FAILURES if mode in evidence[focus]]
    anns = [ann for ann in scorer.truth.imgToAnns[identity] if not ann["iscrowd"]]
    return dict(candidate=candidate, pixels=pixels[..., ::-1].copy(), gains=gains, pad=pad,
                tiny=tiny, ds_hits=ds_hits, dense_hits=dense_hits, target_tiles=target_tiles,
                meta=dict(file_name=im["file_name"], image_id=identity, scene_id=im["scene_id"],
                          selected_tile_indices=selected, gate_logits=logits, focus_tile_index=focus,
                          comparison_crop_xyxy=tiles[focus], failures=examples,
                          tiny_gt=len(tiny), selected_tiny_gt=candidate["hits"],
                          selected_tiny_gt_fraction=candidate["coverage"],
                          tiny_gt_category_mix=candidate["mix"],
                          focus_ds_only_tiny_gt_ids=recovered[focus],
                          counts={name: counts(anns, rows) for name, rows in models.items()}))


def draw_box(ax, xyxy, color, style="-", width=0.9, **kwargs):
    from matplotlib.patches import Rectangle

    x0, y0, x1, y1 = xyxy
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                           edgecolor=color, linestyle=style, linewidth=width, **kwargs))


def show_pixels(ax, pixels, bounds):
    x0, y0, x1, y1 = bounds
    left, top, right, bottom = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
    ax.imshow(pixels[top:bottom, left:right], extent=(left, right, bottom, top), interpolation="nearest")
    ax.set(xlim=(x0, x1), ylim=(y1, y0))
    ax.set_axis_off()


def render(scenes, names):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from map_yolo.dual_scale_sparse import INPUT_SHAPE, TILE_COLUMNS, TILE_PX

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 7, "pdf.fonttype": 42, "savefig.facecolor": "white"})
    fig = plt.figure(figsize=(7.12, 5.65))
    grid = fig.add_gridspec(3, 3, left=0.02, right=0.98, top=0.86, bottom=0.12,
                           wspace=0.13, hspace=0.38, width_ratios=(1.05, 0.90, 1.18))
    for col, title in enumerate(("(a) Density-rank gate", "(b) Dense 992 vs. DS M=5", "(c) Raw decoding failures")):
        cell = grid[0, col].get_position(fig)
        fig.text((cell.x0 + cell.x1) / 2, 0.906, title, ha="center", weight="bold", fontsize=9)
    fig.legend(handles=[Line2D([], [], color=COLORS["selected"], lw=2, label="Top-5 tiles"),
                        Line2D([], [], color=COLORS["focus"], lw=2, label="Enlarged tile"),
                        Rectangle((0, 0), 1, 1, color="#4b70a9", alpha=0.55,
                                  label="Higher rank shown with stronger shading")],
               loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=3, frameon=False)
    for row, scene in enumerate(scenes):
        meta, pixels = scene["meta"], scene["pixels"]
        height, width = pixels.shape[:2]
        sy, sx = scene["gains"]
        left, top = scene["pad"]
        ax = fig.add_subplot(grid[row, 0])
        canvas_h, canvas_w = INPUT_SHAPE
        ax.add_patch(Rectangle((0, 0), canvas_w, canvas_h, color="#242837", zorder=0))
        ax.imshow(pixels, extent=(left, left + width * sx, top + height * sy, top), interpolation="nearest")
        ranks = sorted(range(len(meta["gate_logits"])), key=lambda t: (-meta["gate_logits"][t], t))
        for rank, tile in enumerate(ranks):
            tr, tc = divmod(tile, TILE_COLUMNS)
            x, y = tc * TILE_PX, tr * TILE_PX
            ax.add_patch(Rectangle((x, y), TILE_PX, TILE_PX, facecolor="#476fae", edgecolor="none",
                                   alpha=0.07 + 0.48 * (1 - rank / (len(ranks) - 1))))
            draw_box(ax, (x, y, x + TILE_PX, y + TILE_PX), "white", width=0.35, alpha=0.62)
        for tile in [*meta["selected_tile_indices"], meta["focus_tile_index"]]:
            tr, tc = divmod(tile, TILE_COLUMNS)
            x, y = tc * TILE_PX + 2, tr * TILE_PX + 2
            color = COLORS["focus"] if tile == meta["focus_tile_index"] else COLORS["selected"]
            draw_box(ax, (x, y, x + TILE_PX - 4, y + TILE_PX - 4), color, width=1.25)
        ax.set(xlim=(0, canvas_w), ylim=(canvas_h, 0))
        ax.set_axis_off()
        ax.set_title(Path(meta["file_name"]).name, fontsize=7, pad=4)

        ax = fig.add_subplot(grid[row, 1])
        show_pixels(ax, pixels, meta["comparison_crop_xyxy"])
        for ann in scene["tiny"]:
            aid = ann["id"]
            if scene["target_tiles"][aid] != meta["focus_tile_index"]:
                continue
            ds_hit, dense_hit = scene["ds_hits"].get(aid), scene["dense_hits"].get(aid)
            if ds_hit:
                draw_box(ax, ds_hit[0]["xyxy"], COLORS["shared" if dense_hit else "recovered"],
                         "-" if dense_hit else "-.", 1.05)
            elif dense_hit:
                draw_box(ax, dense_hit[0]["xyxy"], COLORS["dense"], ":", 1.1)
            else:
                draw_box(ax, gt_box(ann), COLORS["missed"], "--", 0.85)
        ax.set_title(f"Tile {meta['focus_tile_index']}  |  {len(meta['focus_ds_only_tiny_gt_ids'])} DS-only tiny TP",
                     fontsize=7, pad=4)

        details = grid[row, 2].subgridspec(2, len(meta["failures"]), height_ratios=(1, 0.27),
                                            hspace=0.02, wspace=0.15)
        for col, case in enumerate(meta["failures"]):
            ax = fig.add_subplot(details[0, col])
            show_pixels(ax, pixels, case["crop_xyxy"])
            draw_box(ax, case["gt_xyxy"], COLORS["missed"], "--", 1.25, zorder=4)
            draw_box(ax, case["predicted_xyxy"], COLORS["raw"], "-", 1.25, zorder=3)
            ax.set_title(f"{FAILURES[case['mode']]}  |  {case['branch']}", fontsize=6.5, pad=4)
            gt_name, pred_name = names[case["gt_category_id"]], names[case["predicted_category_id"]]
            caption = fig.add_subplot(details[1, col])
            caption.set_axis_off()
            caption.text(0.5, 0.98, f"GT {gt_name}\nPred. {pred_name}\n"
                         f"IoU {case['iou']:.3f}  |  score {case['confidence']:.4f}",
                         ha="center", va="top", transform=caption.transAxes, fontsize=6.25, linespacing=1.15)

    labels = [("shared", "-", "TP in both (DS box)"), ("recovered", "-.", "DS-only TP"),
              ("dense", ":", "Dense-only TP"), ("missed", "--", "Missed GT"), ("raw", "-", "Raw DS box")]
    fig.legend(handles=[Line2D([], [], color=COLORS[key], linestyle=style, linewidth=1.4, label=label)
                        for key, style, label in labels], loc="lower center", bbox_to_anchor=(0.5, 0.034),
               ncol=len(labels), frameon=False, columnspacing=1.2, handlelength=1.7)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        fig.savefig(FIGURE.with_suffix(suffix), dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dense-1024", action="store_true", help="also report Dense 1024 counts in JSON")
    args = parser.parse_args()

    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    sys.dont_write_bytecode = True
    os.environ["YOLO_CONFIG_DIR"] = str(DS / "runs/runtime")
    os.environ["MPLCONFIGDIR"] = str(DS / "runs/runtime/matplotlib")
    import torch
    from diagnose_ds_bottleneck import load_per_gt_records
    from eval_controlled_dense import load_dense_ema, load_ds_ema_with_meta
    from eval_route3_fovea_p2 import load_split
    from run_route_b_final_benchmark import FinalQuality, _fusion_config, _validate_freeze
    from stage4_common import sha256

    device = torch.device(args.device)
    lock, digest, _, cohort = _validate_freeze()
    gt, split_meta, _ = load_split("official_val", cohort, digest)
    settings = dict(lock["settings"], half=False)
    scorer = FinalQuality(gt, settings, _fusion_config(settings["fusion"]))
    audit = load_per_gt_records(AUDIT)
    if audit.keys() != scorer.tiny_ids:
        raise ValueError("The M5 audit does not cover the frozen official_val tiny GT IDs")
    pool = candidate_pool(scorer, audit, {image["id"]: image for image in gt["images"]})
    ds, disjoint = load_ds_ema_with_meta(DS_WEIGHTS, BUDGET, device)
    if not disjoint:
        raise ValueError("The archived M5 audit requires disjoint global P4 decoding")
    weights = {"Dense 992": DENSE_992}
    if args.dense_1024:
        weights["Dense 1024"] = DENSE_1024
    dense = {name: load_dense_ema(path, device) for name, path in weights.items()}
    chosen = []
    scenes = []
    used_scene_ids = set()
    with torch.inference_mode():
        while pool and len(scenes) < 3:
            candidate = max(pool, key=lambda item: priority(item, chosen))
            pool.remove(candidate)
            scene_id = candidate["image"]["scene_id"]
            if scene_id in used_scene_ids:
                continue
            scene = compare(candidate, gt, scorer, audit, ds, dense, settings, device)
            if scene is not None:
                chosen.append(candidate)
                scenes.append(scene)
                used_scene_ids.add(scene_id)
                print(f"Selected {scene['meta']['file_name']} (tile {scene['meta']['focus_tile_index']})", flush=True)
    if len(scenes) != 3:
        raise RuntimeError(f"Only {len(scenes)} distinct scenes reproduced both a recovery and an audit failure in one tile")
    names = {category["id"]: category["name"] for category in gt["categories"]}
    render(scenes, names)
    all_weights = {"Map-YOLO-DS (M=5)": DS_WEIGHTS, **weights}
    metadata = dict(split="official_val", annotations_sha256=split_meta["annotations_sha256"],
                    route_b_freeze_sha256=digest, audit=str(AUDIT.relative_to(ROOT)), audit_sha256=sha256(AUDIT),
                    weights={name: dict(path=str(path.relative_to(ROOT)), sha256=sha256(path))
                             for name, path in all_weights.items()},
                    confidence_threshold=CONF, iou_threshold=IOU, raw_candidate_score_floor=RAW_FLOOR,
                    counts_scope="Full image, all classes and sizes, class-aware greedy matching, ignore-region filtered",
                    selection="Distinct scene IDs, at least 65% tiny GT coverage, and a reproduced failure and DS-only TP in the same tile",
                    boxes="xyxy in original image pixels", tiles="zero-based row-major, 3 rows by 5 columns",
                    scenes=[scene["meta"] for scene in scenes])
    METADATA.parent.mkdir(parents=True, exist_ok=True)
    METADATA.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {FIGURE}.pdf, {FIGURE}.png and {METADATA}", flush=True)


if __name__ == "__main__":
    main()
