"""离线分析置信度网格及候选覆盖，保留锁定的原始决策。"""

from collections import defaultdict
import math

import numpy as np

from run_yolo_crop_adaptation import as_rows, matching_state
from run_yolo_scaled_pair import load_protocol
from stage4_common import ROOT, load_preds, load_split, read_json, save_json
from study_multires import coverage


def measure(objects, states, encoded_cutoff, size):
    tiny = [row for row in objects if row["ref_side"] < size]
    missed = {row["annotation_id"] for row in tiny if row["conf_cls"] is None or row["conf_cls"] < .5}
    found = {row["annotation_id"] for row in tiny if row["annotation_id"] in missed and row["conf_cls"] is not None
             and row["conf_cls"] >= encoded_cutoff}
    added_fp = sum(np.count_nonzero((s["state_cls"] == 0) & (s["scores"] < .5) & (s["scores"] >= encoded_cutoff))
                   for s in states.values())
    return missed, found, added_fp / len(states)


def run():
    plan, config = load_protocol()
    output = ROOT / config["output"] / "crop-ablation"
    policy = read_json(ROOT / "configs/multi_resolution.json")
    archive = ROOT / "runs/stage4/resolution/T0_640-20261201-082354"
    report, cuts = {}, {}
    for split in ("parameters", "development"):
        gt = load_split(split)
        base = {i: as_rows(arr) for i, arr in load_preds(archive / f"{split}-1280.pkl.gz").items()}
        candidates = read_json(output / f"windows-{split}.json")
        local = read_json(output / f"raw-tiny-crop-{split}.json")
        report[split] = {}
        for name, preds in local.items():
            objects, states = matching_state(gt, base, {int(i): rows for i, rows in preds.items()}, policy)
            if split == "parameters":
                fp_scores = np.concatenate([s["scores"][(s["scores"] < .5) & (s["state_cls"] == 0)]
                                            for s in states.values()])
                allowed = math.floor(plan["max_added_fp_per_image"] * len(states))
                if len(fp_scores) > allowed:
                    next_excluded = np.sort(fp_scores)[::-1][allowed]
                    # 向上越过第一个超预算的 FP；同分时一起排除。
                    cuts[name] = float(np.nextafter(next_excluded, .5))
                else:
                    cuts[name] = .0005
            missed, found, fp = measure(objects, states, cuts[name], policy["tiny_px"])
            missed_by_image = defaultdict(list)
            for annotation in gt["annotations"]:
                if annotation["id"] in missed:
                    missed_by_image[annotation["image_id"]].append(annotation)
            covered = sum(int(coverage(rows, candidates[str(i)], .5).sum()) for i, rows in missed_by_image.items())
            report[split][name] = dict(confidence=2 * cuts[name], missed_tiny=len(missed), covered=covered,
                                       recovered=len(found), recovered_ids=sorted(found), added_fp_per_image=fp)
    save_json(output / "exploratory-exact-budget.json", report)
    for split, arms in report.items():
        print(split, {name: {k: v for k, v in row.items() if k != "recovered_ids"} for name, row in arms.items()})


if __name__ == "__main__":
    run()
