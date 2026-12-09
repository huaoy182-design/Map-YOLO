# Paper 1 Experimental Protocol — Map-YOLO-DS (IEEE TCSVT)

- **Document Version / Freeze Date**: v1.0 (2026-12-07)
- **Target Venue**: IEEE Transactions on Circuits and Systems for Video Technology (IEEE TCSVT; Regular Paper <= 14 pages; working abstract 150–200 words)
- **Working Title**: *Map-YOLO-DS: Density-Ranked Dual-Scale Block-Sparse Detection for Aerial Tiny Objects*
- **Author / Affiliation**: Haoxuan Yang (杨皓轩), Xidian University (西安电子科技大学)
- **Scope Boundary (Non-Claims)**: This study strictly evaluates single-backbone dual-scale block-sparse feature extraction (`DualScaleSparseDetector`), ListNet density-ranking tile gating, stride-16 spatial disjointness, and unified scale-unrestricted NWD-TAL. It makes **zero claims** regarding pixel-level crop reinspection (`Map-YOLO-PX`), P3 window selection, canvas packing, CTCF/CTCF-Confirm fusion, or 4K–8K memory-bounded stress tests.

---

## 1. Pre-Registered Falsifiable Hypothesis & Strongest Counterexample

- **Central Falsifiable Hypothesis ($H_{\text{DS}}$)**: Under matched counted FLOPs, matched initialization (`T0_640`), and an identical 35-epoch fine-tuning recipe on scene-disjoint VisDrone training data, a single-backbone dual-scale block-sparse detector (`DualScale-Disjoint` with density-ranked top-$M$ high-resolution tile processing) achieves higher tiny-object accuracy ($\text{Tiny AP}_{50:95}$ and iso-FP tiny recall) than a uniformly downscaled dense detector (`Dense-EqualCompute`) at the same computational budget, while maintaining comparable or lower FP16 CUDA Graph P90 latency and lower peak GPU memory than `Dense-1280`.
- **Strongest Counterexample ($H_0$)**: A fully fine-tuned smaller-input dense detector (`Dense-EqualCompute`, e.g., long side ~960–1024 matching DS $M=5/6$ FLOPs) trained under the exact same 35-epoch NWD-TAL recipe achieves equal or higher $\text{Tiny AP}_{50:95}$, iso-FP tiny recall, and $\text{All AP}_{50:95}$ at the same or lower FLOPs and P90 latency.
- **Pre-Specified Decision / Scope-Down Rule**:
  1. If `Dense-EqualCompute` (35-epoch matched recipe) dominates `DualScale-Rank` on $\text{Tiny AP}_{50:95}$ and iso-FP tiny recall across paired seeds (42, 43, 44), **reject $H_{\text{DS}}$**, report the negative result transparently, diagnose the gate-coverage-to-detection gap (Section 3.3), and downgrade claims to engineering findings or mark manuscript status as **Needs Further Research** (do NOT fall back to comparing only against `Dense-1280`).
  2. If `DualScale-Rank` beats `Dense-EqualCompute` on $\text{Tiny AP}_{50:95}$ / iso-FP tiny recall with consistent multi-seed direction and positive scene-bootstrap 95% CI, retain the core claim while transparently reporting any remaining $\text{All AP}_{50:95}$ or latency trade-offs versus `Dense-1280` (both historical 15-epoch and controlled 35-epoch).

---

## 2. Frozen Datasets, Splits & Leakage Controls

Verified cryptographically in `revision/shared/data_and_split_audit.json`:

| Split | Images | Scenes | Role (Frozen) | Overlap Check |
|---|---:|---:|---|---|
| `train_pool` (`runs/stage4/data/yolo/images/train`) | 4,306 | 136 | Sole gradient-update training pool | 0 image & 0 scene overlap with all eval splits |
| `train_monitor` (`runs/stage4/data/yolo/images/val`) | 80 | 22 | Sole checkpoint selection (`best.pt` via lowest EMA `box_loss + cls_loss`) | 0 image & 0 scene overlap with train/clean/val/test |
| `clean_100` (`development_50` + `parameters_50`) | 100 | 26 | Equal-compute screening, threshold/penalty calibration, operating-point lock | 0 image & 0 scene overlap with train/monitor/val/test |
| `official_val` (`VisDrone2019-DET-val`) | 548 | 76 | Primary benchmark reporting (disclosed historical development exposure) | 0 overlap with train/monitor/clean/test |
| `test-dev` (`VisDrone2019-DET-test-dev`) | 1,610 | 61 | Held-out evaluation (disclosed prior read-only reporting in v1–v5; **strictly forbidden** for any new hyperparameter/seed/threshold/model selection) | 0 overlap with all other splits |

- **Initializer Provenance Disclosure**: `T0_640` (`sha256: 6b13ba07...`) was trained for 30 epochs on `train_pool` (4,306 imgs, monitored on `train_monitor` 80 imgs) starting from Stage-3 `last.pt` (`a17a14d5...`, 8 epochs on `train_pilot` 1,200 imgs, monitored on `train_monitor` 80 imgs, initialized from `weights/yolo26n.pt`). Neither `T0_640` nor Stage-3 ever trained or validated on `official_val` or `test-dev`. However, `official_val` and `test-dev` metrics were previously read during iterative architectural evolution (Fovea-P2 -> SparseP3 -> DualScale); this historical exposure is explicitly disclosed, and all new choices (equal-compute resolution, loss ablations, utility-gate penalty weights, operating thresholds) are locked exclusively on `train_monitor` / `clean_100`.
- **Second Dataset Plan**: Priority is AI-TOD-v2 or UAVDT if available without unauthorized data-agreement acceptance. Local disk audit (2026-12-07) confirms VisDrone and native DOTA-v1.0 val (458 images) are present; AI-TOD-v2 and UAVDT are absent locally. We will evaluate cross-dataset zero-shot transfer on native DOTA-v1.0 (vehicle HBB protocol, clearly separated from VisDrone 640-ref tiny protocol) and provide exact reproducible commands for AI-TOD-v2 / UAVDT once provided by the author.

---

## 3. Unified Controlled Training & Evaluation Protocol

### 3.1 Equal-Compute Screening (Stage 1A)
- Measure actual letterbox shapes, exact `FlopCounterMode` counted GFLOPs, isolated-process peak `allocated`/`reserved` VRAM (MiB), and paired rotated FP16 CUDA Graph latency (30 frozen test-dev images × 2 repeats, batch=1) for Dense long sides `{640, 768, 832, 896, 960, 992, 1024, 1088, 1152, 1280}` (both auto-rect and static single-graph 0.6-aspect control) alongside `DualScale M={4,5,6,8}`.
- Select the closest equal-compute Dense point matching `DS M=5` (8.14 GFLOPs) and document adjacent bracket points matching `M=6` (9.10 GFLOPs) and `M=8` (11.01 GFLOPs).

### 3.2 Unified 35-Epoch Controlled Training Plan (Stage 1B & Stage 2)
All newly trained models share:
- **Initializer**: Frozen `T0_640` (`sha256: 6b13ba07dc28e87fc8c4c14a9a7b926e4d206f6527a4dc127ebd047e4a3a7b66`).
- **Dataset & Augmentation**: `train_pool` (4,306 imgs), `mosaic=0.8` closed at last 7 epochs (`close_mosaic=7`), scale `(0.5, 1.5)`, translate `0.1`, HSV `(0.015, 0.7, 0.4)`, horizontal flip `0.5`, min box side `2 px`.
- **Loss & Assignment**: Unified `NWDAwareTaskAlignedAssigner` (`topk=10`, `tal_nwd_weight=0.5`, `tal_nwd_max_px=32.0`, `decouple_tal_quality=True`), NWD-CIoU box regression (`box_gain=7.5`), ignore-region-masked classification BCE (`cls_gain=0.5`).
- **Optimization & Schedule**: `AdamW`, effective batch size `8` (micro-batch `4 × 2` grad-accum if VRAM exceeds 5.5 GiB at 1280, else micro-batch `8`), 35 epochs, 1-epoch linear warmup (`0.1×`), cosine decay (`0.05×`), `lr_backbone=4e-4` (plus `lr_sparse=6e-4`, `lr_gate=1.5e-3` for DS extra modules), weight decay `5e-4`, grad clip `10.0`, AMP FP16 (`init_scale=256`), `ModelEMA` (`decay=0.9999`, `tau=2000`).
- **Checkpoint Selection**: Strictly lowest EMA `box_loss + cls_loss` on `train_monitor` (80 images); also archive `epoch15.pt`, `epoch25.pt`, `last.pt` to inspect convergence curves against historical 15-epoch `T0_1280`.
- **Seeds**: Paired pilot on seed `42` first (reusing already-qualified `dual_scale_rank_e35_s42` after verifying config & SHA-256!), then extend core comparison (`Dense-EqualCompute`, `Dense-1280`, `DS-Rank`) to 3 pre-fixed seeds `{42, 43, 44}`. Single-seed ablations explicitly marked.

### 3.3 Controlled Ablations (Single-Factor Changes Only)
1. **Gate Objective (35 epochs, `close_mosaic=7`, identical recipe)**: `Binary BCE` vs `Count-Weighted BCE` (intermediate control) vs `Count-Weighted BCE + ListNet` (`density_rank`). Quantify training GT-guided tile selection vs inference predicted-gate gap.
2. **Spatial Disjointness (single factor)**: `DualScale` with `disjoint_global_p4=True` vs `disjoint_global_p4=False` — separately measuring (a) inference-only toggle on the same trained weights and (b) full retrained ablation.
3. **Bottleneck Audit ("Selected but Missed")**: Per-GT-ID one-to-one matching producing 2×2 table (`selected & detected`, `selected & missed`, `unselected & detected`, `unselected & missed`) stratified by scene, and mutually exclusive failure taxonomy (`no_candidate`, `localization_offset`, `wrong_class`, `low_score`, `nms_suppressed`, `tile_edge_truncated`) + marginal M=5 -> M=8 gain/loss curves + selector controls (`random`, `fixed_spatial_prior`, `binary_occ`, `density_rank`, `oracle_upper_bound`).
4. **Marginal-Gain Utility Gate (Hypothesis / Exploratory)**: Train-side frozen-model counterfactual tile ablation labels -> pilot predictability check on `clean_100` -> adopt only if beating `density_rank` at identical $M$ and training budget; otherwise retain negative result honestly.
5. **External Baselines**: Distinguish (a) official code reproduction (ESOD if feasible in local env, CEASC/QueryDet if reproducible), (b) same-backbone mechanism control, and (c) published literature values (never conflating approximate re-implementations with original methods).

---

## 4. Metrics, Operating Points & Statistical Inference

- **Primary Metrics**:
  - Standard VisDrone-COCO `All AP50:95`, `All AP50` (10 classes, ignore regions excluded per official `dropObjectsInIgr.m`, `max_det=500`).
  - Custom `Tiny AP50:95` & `Tiny AP50` (explicitly defined as `area < 12^2 = 144 px^2` at 640-px reference scale; NOT cross-compared with DOTA native `<= 32^2` HBB).
  - Working-point `Tiny Recall@0.25` and `Tiny FP/img` at `conf=0.25, IoU=0.50`.
  - **Two distinct Iso-FP metrics**: (a) post-hoc threshold-swept `Iso-FP Tiny Recall` matching reference FP/img, and (b) **deployment-calibrated Iso-FP**: threshold locked strictly on `clean_100` then evaluated on `official_val` / `test-dev`, reporting BOTH recall and actual achieved `FP/img`.
- **Runtime & Memory**: Batch=1, FP16, isolated CUDA process per method for peak `allocated` & `reserved` VRAM (+ device-level `mem_get_info`), paired rotated CUDA Graph timing separating decode/preprocess/H2D/forward/postprocess/total, with explicit static-shape Dense control (1 graph vs 2).
- **Uncertainty**: Paired scene-level bootstrap (`B = 2,000` resamples with scene-weight preservation) computing 95% CIs for AP differences and paired P90 latency difference (`P90(A) - P90(B)`, NEVER P90 of per-image differences). Separately report seed variance across `{42, 43, 44}`.

---

## Amendment Log
- *2026-12-07 (v1.0)*: Initial freeze prior to running DS screening and controlled training.
