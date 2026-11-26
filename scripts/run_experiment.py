"""实验入口。保存配置、文件指纹和软件环境，然后顺序启动两条基线。"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from map_yolo.config import load_config


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def launch(config_file):
    cfg = load_config(config_file)
    now = datetime.now().astimezone()
    folder = ROOT / cfg["output_root"] / now.strftime("%Y%m%d-%H%M%S-%f")
    folder.mkdir(parents=True, exist_ok=False)
    print(f"输出目录 {folder}", flush=True)
    snapshot = folder / "config.json"
    save_json(snapshot, cfg)
    inputs = [cfg["weights"], *cfg["images"]]
    sources = sorted((ROOT / "src/map_yolo").glob("*.py")) + [Path(__file__).resolve()]
    manifest = dict(schema_version=2, started=now.isoformat(), status="running",
                    sha256_config=sha256(snapshot),
                    sha256_inputs={name: sha256(ROOT / name) for name in inputs},
                    sha256_code={p.relative_to(ROOT).as_posix(): sha256(p) for p in sources})
    manifest_path = folder / "manifest.json"
    save_json(manifest_path, manifest)
    env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED=str(cfg["seed"]),
               PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    try:
        with (folder / "run.log").open("x", encoding="utf-8") as log:
            # 在独立进程中检查算子，结束后会释放它的 CUDA 上下文。
            probe = [sys.executable, "-m", "map_yolo.environment", "--device", cfg["device"],
                     "--output", str(folder / "environment.json")]
            subprocess.run(probe, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            with (folder / "pip-freeze.txt").open("wb") as stream:
                subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=stream, check=True, env=env)
            for mode in cfg["modes"]:
                cmd = [sys.executable, "-m", "map_yolo.experiment", str(snapshot), mode, str(folder / mode)]
                print(f"启动 {mode}", flush=True)
                log.write(f"\n[{mode}]\n")
                log.flush()
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        manifest["status"] = "completed"
    except BaseException as exc:
        manifest.update(status="failed", error=str(exc))
        print(f"实验中断，已保存记录。请检查 {folder}", file=sys.stderr)
        raise
    finally:
        manifest["finished"] = datetime.now().astimezone().isoformat()
        save_json(manifest_path, manifest)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/baseline.json")
    launch(parser.parse_args().config)
