"""第四阶段剩余流水线，可断点续跑：每步完成后写 runs/stage4/pipeline/<step>.done，重跑时跳过。

取舍完全按 configs/stage4/selection_rule.json 机械执行（只用 parameters 与 development），
official_val 只在所有配置冻结后统一评价。每个训练与评价都在独立子进程中运行。
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [str(ROOT / ".venv/Scripts/python.exe"), "-X", "utf8"]
OUT = ROOT / "runs/stage4"
PIPE = OUT / "pipeline"
CFG = ROOT / "configs/stage4"
S3 = "runs/stage3/training/20261127-112012-937441/weights/last.pt"
LOG = PIPE / "pipeline.log"


def log(msg):
    PIPE.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def step(name):
    def deco(fn):
        def run(*a, **k):
            mark = PIPE / f"{name}.done"
            if mark.exists():
                return json.loads(mark.read_text(encoding="utf-8") or "null")
            log(f"START {name}")
            result = fn(*a, **k)
            mark.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
            log(f"DONE {name} {json.dumps(result, ensure_ascii=False)[:300]}")
            return result
        return run
    return deco


def sh(args, logname):
    with open(OUT / "pipeline" / f"{logname}.log", "a", encoding="utf-8") as f:
        r = subprocess.run(PY + args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode:
        log(f"FAILED {logname} (exit {r.returncode})")
        raise SystemExit(r.returncode)


def train(name):
    if not (OUT / "training" / name / "stage4_training.json").exists():
        sh(["scripts/stage4_train.py", str(CFG / f"{name}.json")], f"train_{name}")
    return str(OUT / "training" / name / "stage4_training.json")


def w(tag):
    return f"runs/stage4/training/{tag}/weights/last.pt"


def write_jobs(name, jobs):
    path = CFG / f"{name}.json"
    path.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    return str(path)


def ev(tag, split):
    imgsz = tag.split("@")[1]
    return json.loads((OUT / "models" / tag / f"evaluation-{split}-{imgsz}.json").read_text(encoding="utf-8"))


def primary(tag):
    vals = [ev(tag, s)["budgets"]["10"]["regular_plus"] for s in ("parameters", "development")]
    large = [ev(tag, s)["confs"]["0.25"]["groups"]["large"]["any"]["recall"] for s in ("parameters", "development")]
    return sum(vals) / 2, sum(large) / 2


@step("variants_trained")
def variants_trained():
    for name in ("T6_env",):
        train(name)
    sh(["scripts/stage4_hardmine.py", "--weights", w("T0_512"), "--imgsz", "512", "--tag", "T0_512"], "hardmine")
    h = json.loads((OUT / "hardmine/T0_512/hardmine.json").read_text(encoding="utf-8"))
    (CFG / "T5_hm.json").write_text(json.dumps(dict(
        name="T5_hm", init=S3, data="runs/stage4/hardmine/T0_512/dataset.yaml",
        note="单变量：困难样本过采样（T0_512 在训练池上漏检常规及较大目标的图像额外重复 1–2 次），轮数按列表长度缩短以保持总迭代数",
        train=dict(epochs=h["equal_iteration_epochs"], imgsz=512, batch=16, workers=4), recall={}),
        ensure_ascii=False, indent=1), encoding="utf-8")
    for name in ("T5_hm", "T3_sw", "T0_320"):
        train(name)
    return h


@step("variants_evaluated")
def variants_evaluated():
    sh(["scripts/stage4_eval_models.py", str(CFG / "eval_strategies.json")], "eval_strategies")
    return True


@step("selection")
def selection():
    base_p, base_l = primary("T0_512@512")
    rows, accepted = {}, []
    for t in ("T1_ign", "T2_tiny", "T3_sw", "T4_ms", "T5_hm", "T6_env"):
        p, l = primary(f"{t}@512")
        ok = (p - base_p) >= 0.01 and (base_l - l) <= 0.02
        rows[t] = dict(primary=p, large=l, delta_primary=p - base_p, delta_large=l - base_l, accepted=ok)
        if ok:
            accepted.append(t)
    return dict(baseline=dict(primary=base_p, large=base_l), variants=rows, accepted=accepted)


@step("combination")
def combination():
    sel = selection()
    acc = sel["accepted"]
    if len(acc) < 2:
        best = acc[0] if acc else "T0_512"
        return dict(trained=False, final=best, reason="接受的单变量少于 2 个，不需要组合")
    recall, extra, data, epochs, notes = {}, {}, None, 30, []
    for t in acc:
        c = json.loads((CFG / f"{t}.json").read_text(encoding="utf-8"))
        recall.update(c.get("recall", {}))
        tr = c.get("train", {})
        if "multi_scale" in tr:
            extra["multi_scale"] = tr["multi_scale"]
        if c.get("data"):
            data, epochs = c["data"], tr["epochs"]
        notes.append(t)
    cfg = dict(name="T7_comb", init=S3, note="组合：" + " + ".join(notes),
               train=dict(epochs=epochs, imgsz=512, batch=16, workers=4, **extra), recall=recall)
    if data:
        cfg["data"] = data
    (CFG / "T7_comb.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    train("T7_comb")
    jobs = write_jobs("eval_T7", [dict(tag="T7_comb@512", weights=w("T7_comb"), imgsz=512)])
    sh(["scripts/stage4_eval_models.py", jobs], "eval_T7")
    best_single = max(acc, key=lambda t: sel["variants"][t]["primary"])
    p7, _ = primary("T7_comb@512")
    final = "T7_comb" if p7 >= sel["variants"][best_single]["primary"] else best_single
    return dict(trained=True, components=acc, t7_primary=p7, best_single=best_single,
                best_single_primary=sel["variants"][best_single]["primary"], final=final)


def final_cfg():
    final = combination()["final"]
    return final, json.loads((CFG / f"{final}.json").read_text(encoding="utf-8"))


@step("dtab")
def dtab():
    final, cfg = final_cfg()
    cfg = dict(cfg, name="T8_dtab", note=f"结构消融：最终训练策略 {final} + C3k2_DTAB（第 6、8 层）",
               structure=dict(layers=[6, 8]))
    (CFG / "T8_dtab.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    train("T8_dtab")
    jobs = write_jobs("eval_T8", [dict(tag="T8_dtab@512", weights=w("T8_dtab"), imgsz=512)])
    sh(["scripts/stage4_eval_models.py", jobs], "eval_T8")
    p8, l8 = primary("T8_dtab@512")
    pf, lf = primary(f"{final}@512")
    return dict(base=final, base_primary=pf, base_large=lf, dtab_primary=p8, dtab_large=l8,
                accepted=(p8 - pf) >= 0.01 and (lf - l8) <= 0.02)


@step("capacity")
def capacity():
    final, cfg = final_cfg()
    jobs = []
    for size in ("n", "s", "m"):
        name = f"C_{size}"
        c = dict(cfg, name=name, init=f"weights/yolo26{size}.pt",
                 note=f"容量对比：YOLO26{size}，COCO 官方权重初始化，训练策略同 {final}")
        c.pop("structure", None)
        (CFG / f"{name}.json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
        train(name)
        jobs.append(dict(tag=f"{name}@512", weights=w(name), imgsz=512))
    sh(["scripts/stage4_eval_models.py", write_jobs("eval_capacity", jobs)], "eval_capacity")
    return {j["tag"]: primary(j["tag"]) for j in jobs}


def all_jobs():
    jobs = json.loads((CFG / "eval_strategies.json").read_text(encoding="utf-8"))
    for name in ("eval_T7", "eval_T8", "eval_capacity"):
        if (CFG / f"{name}.json").exists():
            jobs += json.loads((CFG / f"{name}.json").read_text(encoding="utf-8"))
    return jobs


@step("official_val")
def official_val():
    path = write_jobs("eval_all", all_jobs())
    sh(["scripts/stage4_eval_models.py", path, "--splits", "official_val"], "eval_official")
    return path


@step("robustness")
def robustness():
    final, _ = final_cfg()
    runs = {}
    tags = ["T0_512", "T6_env", final, "T8_dtab"]
    for tag in dict.fromkeys(tags):
        run = OUT / "robustness" / f"{tag}-512"
        sh(["scripts/stage4_robustness.py", "--weights", w(tag), "--imgsz", "512", "--tag", tag, "--run", str(run),
            "--splits", "parameters", "official_val", "--lowlight-ids", "runs/stage4/data/lowlight.json"],
           f"robust_{tag}")
        runs[tag] = str(run)
    return runs


@step("postprocess")
def postprocess():
    final, _ = final_cfg()
    run = OUT / "postprocess" / f"{final}-512"
    sh(["scripts/stage4_postprocess.py", "--weights", w(final), "--imgsz", "512", "--tag", final, "--run", str(run),
        "--splits", "parameters", "official_val"], "postprocess")
    return str(run)


@step("threshold_interface")
def threshold_interface():
    final, _ = final_cfg()
    m = OUT / "models" / f"{final}@512"
    sh(["scripts/stage4_threshold.py", "--param-preds", str(m / "parameters-512.pkl.gz"), "--imgsz", "512",
        "--eval-splits", "development", "official_val", "--eval-preds", str(m / "development-512.pkl.gz"),
        str(m / "official_val-512.pkl.gz"), "--output", str(OUT / "threshold" / f"{final}.json")], "threshold")
    sh(["scripts/stage4_interface_eval.py", "--imgsz", "512", "--param-preds", str(m / "parameters-512.pkl.gz"),
        "--val-preds", str(m / "official_val-512.pkl.gz"), "--output", str(OUT / "interface" / f"{final}.json")],
       "interface")
    for tag in dict.fromkeys(("T0_640@640", "T0_512@512", f"{final}@512")):
        sh(["scripts/stage4_cases.py", "--preds", str(OUT / "models" / tag / f"official_val-{tag.split('@')[1]}.pkl.gz"),
            "--imgsz", tag.split("@")[1], "--output", str(OUT / "cases" / tag.replace("@", "-"))], "cases")
    return final


@step("timing")
def timing():
    final, _ = final_cfg()
    jobs = [dict(tag=f"res{R}", weights=w("T0_640"), imgsz=R) for R in (256, 320, 416, 512, 640, 960, 1280)]
    jobs += [dict(tag="S3w@640", weights=S3, imgsz=640), dict(tag="S3w@1280", weights=S3, imgsz=1280)]
    jobs += [dict(tag=f"final_{m}", weights=w(final), imgsz=512, mode=m, conf=c)
             for m, c in (("nms", 0.25), ("nms", 0.05), ("agnostic", 0.05), ("soft", 0.05), ("objectness", 0.05),
                          ("e2e", 0.05))]
    jobs[-6]["tag"] = "final_nms_conf0.25"
    jobs[-5]["tag"] = "final_nms_conf0.05"
    jobs.append(dict(tag="final_nms_fp16", weights=w(final), imgsz=512, mode="nms", conf=0.25, half=True))
    for tag in ("T8_dtab", "C_n", "C_s", "C_m"):
        jobs.append(dict(tag=f"{tag}@512", weights=w(tag), imgsz=512, mode="nms", conf=0.25))
    path = write_jobs("timing_jobs", jobs)
    sh(["scripts/stage4_timing.py", path, "--output", str(OUT / "timing/timing.json")], "timing")
    return str(OUT / "timing/timing.json")


if __name__ == "__main__":
    log("pipeline start")
    for fn in (variants_trained, variants_evaluated, selection, combination, dtab, capacity, official_val,
               robustness, postprocess, threshold_interface, timing):
        fn()
    log("pipeline finished")
