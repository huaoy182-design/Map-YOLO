# Map-YOLO Dual-Paper Revision Workspace (`revision/`)

- **Author**: Haoxuan Yang (杨皓轩), Xidian University (西安电子科技大学)
- **Task Specification**: `E:\论文\Map-YOLO_DS-TCSVT_PX-JSTARS_Agent (1).md`
- **Isolation Policy**: All original manuscripts (`paper/`, `journal_submission/`), weights (`weights/`, `runs/`), configs (`configs/`), and datasets remain untouched and read-only. All new audits, protocols, scripts, training checkpoints, results, and separated manuscripts live strictly under `revision/`.

## Directory Map

| Path | Role |
|---|---|
| `revision/shared/` | Shared cryptographic split/provenance audit (`data_and_split_audit.json`, `native_dota_manifest.csv`), manuscript/evidence audit (`audit.md`, `evidence.csv`, `overlap.csv`), evaluator integrity tests (`tests/test_evaluator_integrity.py`), related-manuscript disclosure, single-GPU queue guide |
| `revision/DS/` | **Paper 1 (IEEE TCSVT)** — `protocol.md`, `run_manifest.csv`, `scripts/`, `runs/`, `results/`, `paper/`, `readiness.md`, `author_notes_zh.md` |
| `revision/PX/` | **Paper 2 (IEEE JSTARS)** — `protocol.md`, `run_manifest.csv`, `scripts/`, `results/`, `paper/`, `readiness.md`, `author_notes_zh.md` |
| `revision/decision.md` | Independence audit, major evidence gaps, priority ordering, and final split vs merge recommendation |

## Mapping to Legacy Repository Directories

| Legacy Path | Mapped Ownership / Role |
|---|---|
| `journal_submission/06_Revised_Paper/` | Reference 13p main + 16p supplement merged draft (frozen archive, never overwritten) |
| `runs/stage4/data/yolo/` | Frozen VisDrone `train_pool` (4,306 imgs, 136 scenes) + `train_monitor` (80 imgs, 22 scenes) |
| `runs/stage4/training/T0_640/weights/last.pt` | Frozen shared initializer (`sha256: 6b13ba07...`) |
| `runs/route_b/baselines/T0_1280/weights/last.pt` | Legacy 15-epoch Dense-1280 baseline (`sha256: c3ad3cef...`) |
| `runs/v3_dual_scale/dual_scale_rank_e35_s42/` | Existing seed-42 35-epoch DS-Rank model (`last.pt`, `best.pt`, `epoch25.pt`, `epoch15.pt`) |
| `runs/v3_dual_scale/dual_scale_e25_s42/` | Existing seed-42 25-epoch DS-Binary model |
| `runs/multiresolution/raw-official_val-{base,C}.jsonl.gz` | Cached VisDrone candidates for PX Section 4.3 causality & counterfactual fusion replay |
| `runs/v2_research/route1_6k8k_upgrade/` | Archived CTCF-Confirm clean_100 lock & 12-mosaic stitched DOTA stress test |
| `E:\论文\DOTAv1\DOTAv1\` | Native DOTA-v1.0 validation set (458 native images incl. 243 >=2K, 127 >=4K, 19 >=6K) |
