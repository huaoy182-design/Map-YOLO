# Map-YOLO-DS: Reproducibility & Evaluation Artifacts

Code, controlled training/evaluation scripts, CUDA Graph latency/VRAM profiling harnesses, bottleneck diagnostics, and summary result tables for:

> **Map-YOLO-DS: Density-Ranked Dual-Scale Block-Sparse Detection for Aerial Tiny Objects**  
> Haoxuan Yang, School of Artificial Intelligence, Xidian University, Xi'an, China (`huaoy182@gmail.com`, ORCID: `0009-0008-5597-6066`)

## Environment
- **OS**: Windows 11 (`10.0.26300`)
- **Python**: `3.12.9`
- **PyTorch / CUDA / cuDNN**: `2.15.0+cu132` / CUDA `13.2` / cuDNN `9.26.0` (`92600`)
- **NVIDIA Driver**: `596.13`
- **Ultralytics**: `8.4.219`
- **Local Evaluation & Profiling GPU**: NVIDIA GeForce RTX 5060 Laptop GPU (8,151 MiB)
- **Cloud Training GPU** (5 controlled 35-epoch ablations/baselines): NVIDIA L4 (22.0 GiB)

## Directory Layout
- `scripts/` — Reproducible training, evaluation, profiling, diagnostic, and plotting scripts:
  - `screen_dense_equal_compute.py` — Isolated-process CUDA Graph / static-graph FLOPs, P90 latency, and peak VRAM screen.
  - `train_dense_controlled.py` — Equal-recipe 35-epoch static Dense training (`Dense 992`, `Dense 1024`, `Dense 1280`).
  - `train_ds_ablation.py` — Controlled 35-epoch DS ablations (`DS-Rank`, `DS-Binary`, `DS-Count+BCE`, `DS-NoDisjoint`).
  - `eval_controlled_dense.py` — Unified frozen `FinalQuality` evaluator across `clean_100`, `official_val`, and `test-dev`.
  - `diagnose_ds_bottleneck.py` — Selected-tile miss taxonomy & selector/disjointness controls.
  - `pilot_marginal_gain_gate.py` — Counterfactual `Delta_TP` utility oracle & clean-100 marginal-gain probe.
  - `eval_ds_external_baselines.py` — External open-source baselines (`T0_640`, `T0_1280`, `YOLO26n-640/1024`, `YOLO26s-640`) with isolated RTX 5060 profiling.
  - `bootstrap_ds_controlled.py` — 2,000-draw paired scene-level AP bootstrap 95% confidence intervals.
  - `plot_ds_controlled_results.py`, `plot_ds_qualitative.py` — Publication-grade figure generation scripts.
- `protocol.md` — Locked experimental protocol and leakage-prevention contract.
- `run_manifest.csv` — Complete provenance ledger (checkpoints, SHA-256 hashes, hardware, splits).
- `results/` — Compact CSV/JSON summary outputs for all profiling, controlled evaluation, paired bootstrap, bottleneck audit, marginal-gain pilot, qualitative metadata, and external baseline benchmarks.
- `paper/figures/` — Vector PDF & 300-DPI PNG figures reproduced from `results/`.

## Quick Reproduction (PowerShell)
```powershell
Set-Location E:\论文\Map-YOLO
$env:PYTHONPATH = "src;scripts"
$env:YOLO_CONFIG_DIR = "E:\论文\Map-YOLO\revision\shared\runtime"
$PY = "E:\论文\Map-YOLO\.venv\Scripts\python.exe"

# 1. Isolated CUDA Graph / static-graph latency & VRAM screen
& $PY revision\DS\scripts\screen_dense_equal_compute.py

# 2. Controlled 35-epoch static Dense training (example: Dense 992)
& $PY revision\DS\scripts\train_dense_controlled.py --name dense_992_static_e35_s42 --height 608 --width 992 --epochs 35 --seed 42

# 3. Unified evaluation across clean_100, official_val, and test-dev
& $PY revision\DS\scripts\eval_controlled_dense.py --kind dense --ckpt revision\DS\runs\dense_992_static_e35_s42\last.pt --name dense_992_static_e35_s42_last --out-dir revision\DS\results\controlled_eval --export-scenes

# 4. Selected-tile bottleneck audit & selector controls
& $PY revision\DS\scripts\diagnose_ds_bottleneck.py --split official_val
```

## Notes
Large model checkpoints (`*.pt`), raw dataset files, and >80 MB per-scene match dumps (`scene_matches_*.json`) are excluded from Git tracking via `revision/.gitignore` and can be regenerated deterministically using the scripts above.
