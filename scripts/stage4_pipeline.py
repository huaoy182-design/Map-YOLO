"""第四阶段剩余流水线，可断点续跑：每步完成后写 runs/stage4/pipeline/<step>.done，重跑时跳过。

取舍完全按 configs/stage4/selection_rule.json 机械执行（只用 parameters 与 development），
official_val 只在所有配置冻结后统一评价。每个训练与评价都在独立子进程中运行。
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = [sys.executable, "-X", "utf8"]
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


KINDS = ("lowlight", "shadow", "haze", "motion_blur", "noise", "low_contrast", "occlusion")


def robust_params(tag):
    """parameters 上的合成扰动召回；返回各扰动大目标召回与最差值（工作点 0.25）。"""
    run = OUT / "robustness" / f"{tag}-512"
    s_path = run / "summary.json"
    if not (s_path.exists() and "parameters" in json.loads(s_path.read_text(encoding="utf-8"))
            and len(json.loads(s_path.read_text(encoding="utf-8"))["parameters"]) >= 12):
        sh(["scripts/stage4_robustness.py", "--weights", w(tag), "--imgsz", "512", "--tag", tag, "--run", str(run),
            "--splits", "parameters", "--lowlight-ids", "runs/stage4/data/lowlight.json"], f"robust_{tag}")
    s = json.loads(s_path.read_text(encoding="utf-8"))["parameters"]
    large = {k: s[k]["0.25"]["large"] for k in KINDS}
    return dict(per_kind=large, worst=min(large.values()), worst_kind=min(large, key=large.get),
                clean=s["clean"]["0.25"]["large"])


@step("deploy")
def deploy():
    clean_final = combination()["final"]
    cfg = json.loads((CFG / f"{clean_final}.json").read_text(encoding="utf-8"))
    if cfg.get("recall", {}).get("env_p", 0) > 0:
        return dict(clean_final=clean_final, deploy=clean_final, reason="干净最优配方已含环境增强")
    t9 = dict(cfg, name="T9_envF", note=f"单变量：在干净最优配方 {clean_final} 上加入环境扰动增强 env_p=0.5",
              recall={**cfg.get("recall", {}), "env_p": 0.5})
    (CFG / "T9_envF.json").write_text(json.dumps(t9, ensure_ascii=False, indent=1), encoding="utf-8")
    train("T9_envF")
    sh(["scripts/stage4_eval_models.py", write_jobs("eval_T9", [dict(tag="T9_envF@512", weights=w("T9_envF"),
                                                                     imgsz=512)])], "eval_T9")
    rf, r9 = robust_params(clean_final), robust_params("T9_envF")
    pf, _ = primary(f"{clean_final}@512")
    p9, _ = primary("T9_envF@512")
    ok = (r9["worst"] - rf["worst"]) >= 0.05 and (pf - p9) <= 0.01
    return dict(clean_final=clean_final, deploy="T9_envF" if ok else clean_final, accepted=ok,
                clean_primary=pf, t9_primary=p9, clean_robust=rf, t9_robust=r9)


def final_cfg():
    final = deploy()["deploy"]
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
    rb, r8 = robust_params(final), robust_params("T8_dtab")
    ok = (p8 - pf) >= 0.01 or ((r8["worst"] - rb["worst"]) >= 0.03 and (pf - p8) <= 0.01)
    return dict(base=final, base_primary=pf, base_large=lf, dtab_primary=p8, dtab_large=l8,
                base_robust=rb, dtab_robust=r8, accepted=ok)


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
    for name in ("eval_T7", "eval_T9", "eval_T8", "eval_capacity"):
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
    tags = ["T0_512", "T6_env", deploy()["clean_final"], final, "T8_dtab"]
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
    jobs.append(dict(tag="T8_dtab@512", weights=w("T8_dtab"), imgsz=512, mode="nms", conf=0.25))
    for tag in ("C_n", "C_s", "C_m"):
        conf = ev(f"{tag}@512", "parameters")["budgets"]["10"]["conf"]
        jobs.append(dict(tag=f"{tag}@512", weights=w(tag), imgsz=512, mode="nms", conf=conf))
    operating = json.loads((CFG / "stage1_operating_point.json").read_text(encoding="utf-8"))
    jobs.append(dict(tag="stage1_interface", weights=operating["weights"], imgsz=operating["imgsz"],
                     interface=operating["interface"], **operating["predict"]))
    if (OUT / "training/T10_tiny_assignment/stage4_training.json").exists():
        jobs.append(dict(jobs[-1], tag="stage1_assignment_interface", weights=w("T10_tiny_assignment")))
    path = write_jobs("timing_jobs", jobs)
    sh(["scripts/stage4_timing.py", path, "--output", str(OUT / "timing/timing.json")], "timing")
    return str(OUT / "timing/timing.json")


if __name__ == "__main__":
    tasks = dict(variants_trained=variants_trained, variants_evaluated=variants_evaluated, selection=selection,
                 combination=combination, deploy=deploy, dtab=dtab, capacity=capacity, official_val=official_val,
                 robustness=robustness, postprocess=postprocess, threshold_interface=threshold_interface, timing=timing)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", nargs="+", choices=tuple(tasks), default=list(tasks))
    args = parser.parse_args()
    log("pipeline start")
    for name in args.steps:
        tasks[name]()
    log("pipeline finished")
