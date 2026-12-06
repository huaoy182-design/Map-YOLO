"""仅复测通过筛查门槛的候选，使用两组新的配对训练种子。"""

import time
from json import JSONDecodeError

from run_yolo_frontier_screen import compare
from run_yolo_training_pilot import evaluate_arm, train_arm, validate
from stage4_common import ROOT, read_json, save_json


def wait_for_external(root):
    deadline = time.monotonic() + 240
    while time.monotonic() < deadline:
        summary = root / "external/external-summary.json"
        if summary.is_file():
            try:
                if set(read_json(summary)) >= {"dota8-coco", "vedai-coco", "vedai-visdrone"}:
                    return
            except JSONDecodeError:
                pass
        time.sleep(5)
    raise TimeoutError("独立外部数据训练还没有完整结束，暂停复测")


def main():
    protocol = read_json(ROOT / "configs/yolo_frontier_screen.json")
    screen = ROOT / protocol["output"]
    initial = read_json(screen / "screen-summary.json")
    candidates = [name for name, row in initial["arms"].items() if row["decision"] == "repeat"]
    if not candidates:
        return
    if len(candidates) != 1:
        raise ValueError("复测脚本只为单一晋级配方分配预算")
    wait_for_external(screen.parent)
    name = candidates[0]
    base = read_json(ROOT / protocol["pilot_config"])
    root = screen.parent / "confirm"
    result = dict(candidate=name, decision="pending", seeds={})
    for seed in (314, 2718):
        config = {**base, "output": str(root / f"seed-{seed}"), "train": {**base["train"], "seed": seed}}
        weights, dataset, output, splits, inputs = validate(config)
        treated = {**config, "train": {**config["train"], **protocol["arms"][name]}}
        arms = [("baseline", config), (name, treated)]
        if seed == 2718:
            arms.reverse()
        paired = {}
        for tag, settings in arms:
            checkpoint = train_arm(tag, 0, settings, weights, dataset, output, inputs)
            paired[tag] = evaluate_arm(tag, checkpoint, settings, output, splits)
        row = compare(paired[name], paired["baseline"], protocol, config["fp_per_image_budget"])
        result["seeds"][str(seed)] = dict(metrics=paired, **row)
        save_json(root / "confirmation.json", result)
        print(f"CONFIRM_DONE {seed} {row['decision']}", flush=True)
    successes = sum(row["decision"] == "repeat" for row in result["seeds"].values())
    result["decision"] = ("retain_candidate" if successes == 2 else "seed_sensitive" if successes else "reject_recipe")
    save_json(root / "confirmation.json", result)


if __name__ == "__main__":
    main()
