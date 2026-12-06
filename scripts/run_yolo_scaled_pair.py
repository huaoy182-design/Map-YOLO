"""扩大训练样本和轮数，配对复核 AdamW 与 MuSGD。"""

from run_yolo_frontier_screen import compare
from run_yolo_training_pilot import evaluate_arm, train_arm, validate
from stage4_common import ROOT, read_json, save_json
from train_scale_specialization import prepare


def load_protocol():
    plan = read_json(ROOT / "configs/yolo_scaled_pair.json")
    config = read_json(ROOT / plan["pilot_config"])
    config.update(train_images=plan["train_images"], monitor_images=plan["monitor_images"], output=plan["output"])
    config["train"].update(plan["train_overrides"])
    return plan, config


def main():
    plan, config = load_protocol()
    dataset = prepare(plan["sample_name"], dict(images=config["train_images"], monitor=config["monitor_images"]),
                      plan["sample_seed"])
    config["dataset"] = str(dataset.relative_to(ROOT))
    weights, _, output, splits, metadata = validate(config)
    save_json(output / "protocol-lock.json", dict(protocol=plan, config=config, inputs=metadata))
    results = {}
    for optimizer in ("MuSGD", "AdamW"):
        arm = {**config, "train": {**config["train"], "optimizer": optimizer}}
        checkpoint = train_arm(optimizer, 0, arm, weights, dataset, output, metadata)
        results[optimizer] = evaluate_arm(optimizer, checkpoint, arm, output, splits)
        save_json(output / "scores.json", results)
        print(f"SCALED_DONE {optimizer}", flush=True)
    rule = read_json(ROOT / plan["screen_protocol"])
    decision = compare(results["MuSGD"], results["AdamW"], rule, config["fp_per_image_budget"])
    choice = "MuSGD" if decision["decision"] == "repeat" else "AdamW"
    save_json(output / "scaled-summary.json", dict(comparison=decision, selected_for_crop=choice, scores=results))


if __name__ == "__main__":
    main()
