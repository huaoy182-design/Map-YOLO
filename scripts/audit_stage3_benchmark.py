"""核对固定窗横向对照实际用了多少相同尺寸的窗口。"""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from run_experiment import save_json
from run_stage2 import read_json


CONTROLLED = ("C", "D7", "D19", "D42", "E", "F", "G")


def read_windows(path):
    result = {}
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["image"] in result:
                raise ValueError(f"有重复图像 {row['image']}：{path}")
            result[row["image"]] = row["crop_boxes"]
    return result


def audit(run, split):
    cfg = read_json(run / "config.json")
    side = cfg["crop_side"]
    output = []
    for budget in cfg["budgets"]:
        work = {}
        different = {}
        count_map = {}
        for method in CONTROLLED:
            stem = run / split / f"{method}-{budget}"
            work[method] = read_windows(Path(str(stem) + "-work.jsonl.gz"))
            ap = read_windows(Path(str(stem) + "-ap.jsonl.gz"))
            if work[method].keys() != ap.keys():
                raise ValueError("工作点与低阈值的图像集合不一致")
            if any(len(boxes) > budget for boxes in work[method].values()):
                raise ValueError(f"超出裁剪预算：{method}-{budget}")
            different[method] = sum(boxes != ap[name] for name, boxes in work[method].items())
            count_map[method] = dict(sorted(Counter(map(len, work[method].values())).items()))
        images = list(work["C"])
        if any(set(images) != data.keys() for data in work.values()):
            raise ValueError("受控方法没有使用同一批图像")
        common_equal = 0
        full_budget_square = []
        for image in images:
            windows = [work[method][image] for method in CONTROLLED]
            common_equal += len({len(items) for items in windows}) == 1
            if all(len(items) == budget and all(x2-x1 == y2-y1 == side for x1,y1,x2,y2 in items)
                   for items in windows):
                full_budget_square.append(image)
        output.append(dict(budget=budget, images=len(images), actual_count_equal=common_equal,
                           exact_count_and_square_windows=len(full_budget_square),
                           exact_images=full_budget_square, actual_count_histograms=count_map,
                           window_differences_at_two_score_floors=different))
    save_json(run / f"window_audit-{split}.json", output)
    for entry in output:
        print(entry["budget"], entry["actual_count_equal"], entry["exact_count_and_square_windows"], entry["images"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="official_val", choices=("parameters", "official_val"))
    args = parser.parse_args()
    audit(args.run, args.split)
