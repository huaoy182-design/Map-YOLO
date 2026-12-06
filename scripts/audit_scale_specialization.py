"""用同一批场景比较尺度训练的同类召回，并审计可靠掩码。"""

import collections
from pathlib import Path

import numpy as np

from stage4_common import ROOT, load_preds, load_split, read_json, save_json, sha256
from stage4_interface_eval import evaluate_masks


RUN = ROOT / "runs/specialization"


def paired_effect(uniform, specialist, images, cutoff, seed, *, split="official_val"):
    """固定工作点，按序列组整组重抽样，保留同图同目标的配对。"""
    stages = [uniform, specialist]
    filename = "objects.json" if split == "official_val" else f"{split}-objects.json"
    objects = [read_json(RUN / "evaluation/confirm" / r["tag"] / filename) for r in stages]
    linked = [{(a["image_id"], a["annotation_id"]): a for a in rows if a["ref_side"] >= cutoff} for rows in objects]
    if linked[0].keys() != linked[1].keys():
        raise ValueError("两组没有评估同一批尺度真值")
    per_scene = collections.defaultdict(lambda: [0, 0, 0])
    for key in linked[0]:
        record = per_scene[images[key[0]]]
        record[2] += 1
        for i, rows in enumerate(linked):
            conf = rows[key]["conf_cls"]
            record[i] += conf is not None and conf >= stages[i]["parameter"]["conf"]
    values = np.array(list(per_scene.values()), dtype=float)
    rng = np.random.default_rng(seed)
    draws = values[rng.integers(0, len(values), (2000, len(values)))].sum(axis=1)
    diffs = (draws[:, 1] - draws[:, 0]) / draws[:, 2]
    a, b, n = values.sum(axis=0)
    return dict(scenes=len(values), gt=int(n), uniform_matches=int(a), specialist_matches=int(b),
                difference=float((b-a)/n), ci95=np.quantile(diffs, [.025, .975]).tolist())


def run():
    cfg = read_json(ROOT / "configs/scale_specialization.json")
    rows = read_json(RUN / "confirm-evaluation.json")
    gt = load_split("official_val")
    groups = {r["id"]: r["scene_id"] for r in gt["images"]}
    dev_groups = {r["id"]: r["scene_id"] for r in load_split("development")["images"]}
    mask_path = RUN / "mask-effects.json"
    effects, masks = {}, read_json(mask_path) if mask_path.exists() else {}
    for size in cfg["sizes"]:
        plain, = [r for r in rows if r["imgsz"] == size and r["mode"] == "uniform"]
        special, = [r for r in rows if r["imgsz"] == size and r["mode"] != "uniform" and not r["tag"].endswith("-p3")]
        result = paired_effect(plain, special, groups, cfg["target_band_480"], cfg["seed"])
        dev = paired_effect(plain, special, dev_groups, cfg["target_band_480"], cfg["seed"], split="development")
        dev["specialist_fp_img"] = special["development"]["fp_per_image"]
        result["development"] = dev
        result["passes_structure_gate"] = (dev["difference"] >= cfg["structural_gate_min_gain"] and
                                            dev["ci95"][0] > 0 and
                                            dev["specialist_fp_img"] <= cfg["fp_per_image_budget"])
        effects[str(size)] = result
    save_json(RUN / "paired-effects.json", effects)
    for row in rows:
        cache = RUN / "evaluation/confirm" / row["tag"] / "official_val.pkl.gz"
        digest = sha256(cache)
        if masks.get(row["tag"], {}).get("predictions_sha256") == digest:
            continue
        pred = load_preds(cache)
        # 阈值和掩码形状在各训练组保持相同，避免把掩码校准混进尺度损失对照。
        masks[row["tag"]] = evaluate_masks(gt, pred, row["imgsz"], .35, .125, kinds=(("shrink", .1),))
        masks[row["tag"]]["predictions_sha256"] = digest
        save_json(mask_path, masks)
        print(row["tag"], flush=True)


if __name__ == "__main__":
    run()
