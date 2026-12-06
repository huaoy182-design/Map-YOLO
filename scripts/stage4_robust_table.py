"""汇总鲁棒性运行：各环境下大目标、常规及较大目标召回与每图 FP，并给出最差环境。"""
import json
import sys
from pathlib import Path

KINDS = ["clean", "lowlight", "shadow", "haze", "motion_blur", "noise", "low_contrast", "occlusion"]
NAT = ["natural_lowlight", "natural_occlusion_0", "natural_occlusion_1", "natural_occlusion_2"]


def rplus(r):
    """由 regular 与 large 的命中数合成 ref≥24 的召回。"""
    g = r["regular_gt"] + r["large_gt"]
    hit = (r["regular_gt"] - r["regular_miss"]) + (r["large_gt"] - r["large_miss"])
    return hit / g if g else None


def table(tags, split, conf="0.25"):
    out = {}
    for tag in tags:
        s = json.loads(Path(f"runs/stage4/robustness/{tag}-512/summary.json").read_text(encoding="utf-8"))[split]
        row = {k: dict(large=s[k][conf]["large"], rplus=rplus(s[k][conf]), fp=s[k][conf]["fp_per_image"],
                       large_miss=s[k][conf]["large_miss"], large_gt=s[k][conf]["large_gt"]) for k in KINDS + NAT if k in s}
        syn = [k for k in KINDS[1:]]
        row["worst_large"] = min((row[k]["large"], k) for k in syn)
        row["worst_rplus"] = min((row[k]["rplus"], k) for k in syn)
        row["mean_large_synthetic"] = sum(row[k]["large"] for k in syn) / len(syn)
        out[tag] = row
    return out


if __name__ == "__main__":
    split = sys.argv[1]
    tags = sys.argv[2:]
    t = table(tags, split)
    json.dump(t, open(f"runs/stage4/robustness/table-{split}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for k in KINDS + NAT + ["worst"]:
        cells = []
        for tag in tags:
            if k == "worst":
                cells.append("%.1f%%（%s）/ %.1f%%（%s）" % (100 * t[tag]["worst_large"][0], t[tag]["worst_large"][1],
                                                           100 * t[tag]["worst_rplus"][0], t[tag]["worst_rplus"][1]))
            elif k in t[tag]:
                r = t[tag][k]
                cells.append("%.1f%% / %.1f%% / %.1f" % (100 * r["large"], 100 * r["rplus"], r["fp"]))
        print("|", k, "|", " | ".join(cells), "|")
    print("| 合成扰动平均（大目标） |", " | ".join("%.1f%%" % (100 * t[g]["mean_large_synthetic"]) for g in tags), "|")
    print({tag: t[tag].get("natural_lowlight", {}).get("large_gt") for tag in tags},
          {tag: t[tag]["natural_occlusion_2"]["large_gt"] for tag in tags})
