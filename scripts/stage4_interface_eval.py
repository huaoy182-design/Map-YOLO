"""任务 E：第一级输出接口与掩码形状比较。

阈值规则（只在 parameters 拆分上确定，之后冻结）：
- 可靠阈值 τ_r：类别无关精确率 ≥ 0.85 的最小置信度；
- 疑似阈值 τ_s：每图类别无关 FP ≤ 20 的最小置信度（τ_s ≤ 置信度 < τ_r 为疑似，只作软提示）。

评价指标：
- 极小目标误遮盖率：ref<12 的真值中，未被可靠检测匹配、但面积 ≥50% 落入可靠掩码的比例；
- 常规及较大目标掩码覆盖率：ref≥24 的真值中面积 ≥50% 落入可靠掩码的比例（第二级可安全排除的已知目标）；
- 掩码面积占比、每图生成耗时；并对照“把疑似目标也做成硬掩码”时的误遮盖率。
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage4_common import image_path, imread, load_preds, load_split, read_json, save_json  # noqa: E402
from map_yolo.recall_metrics import false_positives, match_split  # noqa: E402
from map_yolo.stage1_interface import build_output, coverage, draw_mask  # noqa: E402

KINDS = (("rect", 0.0), ("shrink", 0.1), ("ellipse", 0.0), ("grabcut", 0.0))


def choose_thresholds(gt, preds, imgsz):
    _, images = match_split(gt, preds, input_size=imgsz)
    grid = np.round(np.arange(0.05, 0.9, 0.025), 4)
    tr = next((float(c) for c in grid if (false_positives(images, c, "any")["precision"] or 0) >= 0.85), float(grid[-1]))
    ts = next((float(c) for c in grid if false_positives(images, c, "any")["fp_per_image"] <= 20), tr)
    return tr, min(ts, tr)


def evaluate_masks(gt, preds, imgsz, tr, ts, kinds=KINDS, limit=None):
    objects, _ = match_split(gt, preds, input_size=imgsz)
    boxes = {}
    for ann in gt["annotations"]:
        x, y, w, h = ann["bbox"]
        boxes[ann["id"]] = (x, y, x + w, y + h)
    by_image = {}
    for o in objects:
        by_image.setdefault(o["image_id"], []).append(o)
    res = {f"{k}{'' if s == 0 else s}": dict(tiny=0, tiny_mis=0, reg=0, reg_cov=0, area=0.0, ms=[])
           for k, s in kinds}
    res["rect_with_suspects"] = dict(tiny=0, tiny_mis=0, reg=0, reg_cov=0, area=0.0, ms=[])
    imgs = gt["images"][:limit] if limit else gt["images"]
    for im in imgs:
        dets = preds[im["id"]]
        img = imread(image_path(gt, im))
        objs = by_image.get(im["id"], [])
        for k, s in kinds:
            name = f"{k}{'' if s == 0 else s}"
            out = build_output(dets, img.shape, imgsz, reliable_conf=tr, suspect_conf=ts, mask_kind=k, shrink=s,
                               image=img)
            _acc(res[name], out["reliable_mask"], objs, boxes, tr, out["mask_ms"])
        t0 = time.perf_counter()
        hard = draw_mask(img.shape, dets[dets[:, 4] >= ts, :4], "rect")
        # 此对照只改变掩码覆盖的框。疑似框不能反过来被算成可靠检出。
        _acc(res["rect_with_suspects"], hard, objs, boxes, tr, (time.perf_counter() - t0) * 1e3)
    n = len(imgs)
    for v in res.values():
        v["tiny_mis_rate"] = v["tiny_mis"] / v["tiny"] if v["tiny"] else None
        v["regular_plus_covered"] = v["reg_cov"] / v["reg"] if v["reg"] else None
        v["mask_area_fraction"] = v["area"] / n
        v["mask_ms_mean"] = float(np.mean(v["ms"]))
        v["mask_ms_median"] = float(np.median(v["ms"]))
        del v["ms"]
    return res


def _acc(acc, mask, objs, boxes, thr, ms):
    acc["area"] += float(mask.mean())
    acc["ms"].append(ms)
    for o in objs:
        box = boxes[o["annotation_id"]]
        if o["ref_side"] < 12:
            acc["tiny"] += 1
            found = o["conf_any"] is not None and o["conf_any"] >= thr
            if not found and coverage(mask, box) >= 0.5:
                acc["tiny_mis"] += 1
        elif o["ref_side"] >= 24:
            acc["reg"] += 1
            acc["reg_cov"] += coverage(mask, box) >= 0.5


def main(a):
    out = {}
    pgt = load_split("parameters")
    if a.interface_config:
        interface = read_json(a.interface_config)["interface"]
        tr, ts = (interface[key] for key in ("reliable_conf", "suspect_conf"))
        source = str(a.interface_config)
    else:
        tr, ts = choose_thresholds(pgt, load_preds(a.param_preds), a.imgsz)
        source = "parameters"
    out["thresholds"] = dict(reliable_conf=tr, suspect_conf=ts, chosen_on=source)
    print("thresholds", tr, ts, flush=True)
    kinds = tuple((name, shrink) for name, shrink in KINDS if name in a.kinds)
    for split, path in (("parameters", a.param_preds), ("official_val", a.val_preds)):
        if not path:
            continue
        gt = load_split(split)
        out[split] = evaluate_masks(gt, load_preds(path), a.imgsz, tr, ts, kinds=kinds)
        for k, v in out[split].items():
            print(split, k, {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}, flush=True)
    # 接口样例：一张官方验证图的完整输出（掩码以压缩位图编码）
    if a.val_preds and (a.sample_output or not a.interface_config):
        gt = load_split("official_val")
        im = gt["images"][0]
        img = imread(image_path(gt, im))
        sample = build_output(load_preds(a.val_preds)[im["id"]], img.shape, a.imgsz, reliable_conf=tr,
                              suspect_conf=ts, encode=True)
        sample["image"] = im["file_name"]
        save_json(a.sample_output or Path(a.output).with_name("interface_sample.json"), sample)
    save_json(a.output, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--imgsz", type=int, required=True)
    p.add_argument("--param-preds", required=True)
    p.add_argument("--val-preds")
    p.add_argument("--interface-config", type=Path, help="使用已经冻结的可靠和疑似分数阈值")
    p.add_argument("--kinds", choices=[kind for kind, _ in KINDS], nargs="*", default=[kind for kind, _ in KINDS])
    p.add_argument("--sample-output", type=Path)
    p.add_argument("--output", required=True)
    main(p.parse_args())
