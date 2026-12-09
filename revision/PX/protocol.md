# Paper 2 Experimental Protocol — Map-YOLO-PX (IEEE JSTARS)

- **Document Version / Freeze Date**: v1.0 (2026-12-07)
- **Target Venue**: IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS; Open Access; Abstract 150–250 words)
- **Working Title**: *Map-YOLO-PX: Memory-Bounded Selective Reinspection and Confidence-Calibrated Fusion for Large Aerial Images*
- **Author / Affiliation**: Haoxuan Yang (杨皓轩), Xidian University (西安电子科技大学)
- **Scope Boundary (Non-Claims)**: This study strictly investigates memory-bounded pixel-level selective reinspection (`Scout` -> P3 semantic prior window selection -> dynamic/fixed budget control -> gutter-isolated canvas packing -> `Sniper` crop detection -> `CTCF-Confirm` + optional soft geometric refinement) on large native remote sensing imagery. It makes **zero claims** regarding dual-scale block-sparse pyramids (`Map-YOLO-DS`), ListNet tile gating, stride-16 spatial disjointness, or single-backbone FLOPs reduction.

---

## 1. Pre-Registered Falsifiable Hypothesis & Strongest Counterexample

- **Central Falsifiable Hypothesis ($H_{\text{PX}}$)**: Under an identical strict peak-VRAM ceiling (attainable without host-memory paging or CUDA OOM on an 8 GiB GPU) on large native aerial/remote-sensing images (DOTA-v1.0 native validation scenes, especially `>=2048 px` and `>=4000–13383 px` strata), selective P3-guided packed reinspection with monotonic confidence-calibrated confirmation (`CTCF-Confirm`) achieves substantially lower end-to-end latency than full sequential batch-1 tiled inference (`Sequential SAHI`) at comparable VRAM, while preserving Scout matches (`Lost = 0` without coordinate modification) and improving precision–recall ranking over standard NMS and unconfirmed CTCF.
- **Strongest Counterexample ($H_0$)**: Full sequential batch-1 tiled inference (`Sequential SAHI`, processing one 640×640 tile at a time with reused buffers) satisfies the exact same low peak-VRAM ceiling (~200–400 MiB) while achieving substantially higher Tiny AP / recall, or fixed-grid budget-matched cropping matches P3-guided selective reinspection at equal window budgets.
- **Pre-Specified Decision / Scope-Down Rule**:
  1. Never substitute `Full-8192` CUDA OOM as a strawman for `Sequential SAHI`. Always report the exact **time saved vs targets missed** frontier against `Sequential SAHI` under the same peak VRAM ceiling.
  2. If `Map-YOLO-PX` advantage holds only on synthetic stitched mosaics and fails on native DOTA-v1.0 large imagery (`458` images / `>=2048` / `>=4000` / `>=6000` strata), mark manuscript status as **Needs Further Research** or restrict scope strictly to candidate-fusion ranking (`CTCF-Confirm`) with external detector validation.

---

## 2. Frozen Datasets, Native vs Stitched Separation & Integrity

Verified in `revision/shared/data_and_split_audit.json` and `revision/shared/native_dota_manifest.csv`:

1. **Primary Remote Sensing Benchmark — Native DOTA-v1.0 Validation (`E:\论文\DOTAv1\DOTAv1`)**:
   - **Full native cohort**: `458` native images (`165` vehicle-containing, `293` vehicle-empty scenes; `9,825` HBB vehicles from DOTA classes `{9: small-vehicle, 10: large-vehicle}`; `4,678` tiny vehicles with native HBB area `<= 32^2 = 1,024 px^2`).
   - **Resolution strata (strictly separated, no upsampling)**:
     - `<1024 px`: 57 images (33 with vehicles, 1,181 vehicles, 581 tiny)
     - `1024–2047 px`: 158 images (87 with vehicles, 6,498 vehicles, 3,286 tiny)
     - `2048–4095 px`: 167 images (28 with vehicles, 1,287 vehicles, 544 tiny)
     - `4096–5999 px`: 57 images (11 with vehicles, 591 vehicles, 164 tiny)
     - `>=6000 px`: **19 native images** up to `13383×4287` (6 with vehicles, 13 empty, 268 vehicles, 103 tiny)
   - **Vehicle-containing & empty-scene reporting**: Report BOTH (a) full native strata INCLUDING empty scenes (to measure false-positive control & dynamic-budget skipping on empty scenes!) and (b) vehicle-containing subsets for direct comparison with the historical 57-image cohort.
   - **Zero-shot vs supervised**: Explicitly report zero-shot VisDrone->DOTA transfer (`car, van, truck, bus` -> single vehicle class) separately from any DOTA-adapted control; never infer undocumented GSD or flight altitude.
2. **Supplementary Stress Test Only — 12 Stitched 6K–8K Mosaics**:
   - Explicitly relegated to supplementary stress testing (`12` mosaics from `48` distinct DOTA val sources; `1,123` vehicles, `395` tiny; **17 sources overlap** with the historical 57-image cohort, disclosed explicitly; seam-crossing targets audited separately). Never presented as native 8K imagery.
3. **Fusion Diagnosis & Calibration Source — VisDrone2019-DET**:
   - Cached Stage-3/Multiresolution predictions (`runs/multiresolution/raw-official_val-{base,C}.jsonl.gz`, 548 images) for Section 4.3 causal replay.
   - `clean_100` (100 images, 26 scenes, disjoint from train/val/test) strictly for locking fusion/budget thresholds; `official_val` (548) & `test-dev` (1,610) as transfer diagnostics only.

---

## 3. Core Experimental Plan

### 3.1 Cached Fusion Causality & Counterfactual Replay (Section 4.3 — Low-Cost CPU, Stage 1)
- Replay `raw-official_val-base.jsonl.gz` + `raw-official_val-C.jsonl.gz` (C-4 and C-8) by exact GT annotation ID.
- Decompose all 1,463 legacy-fusion losses (`3,664 - 2,201`) in `fuse_preserving` by exact suppressor source, confidence, IoU, insertion order, and `max_det=500` truncation.
- Run counterfactual replay removing sub-threshold (`<0.25`) base boxes from blocking crops, and compare on the EXACT same candidates: `Legacy fuse_preserving`, `Counterfactual No-Subthresh-Base`, `Standard Score-Descending NMS`, `WBF`, `CTCF-M1`, `CTCF-M2`, `Old CTCF (M3)`, `CTCF-Confirm` (unrefined, `Lost=0`), `CTCF-Soft`, and `CTCF-Confirm+Soft`.
- Separately evaluate `SCAHI` on dense pre-NMS outputs (explicitly noting dense-input requirement vs post-NMS box-level inputs).
- Validate transferability on a **second independent detector** (e.g., `weights/yolo26s.pt` or `C_s` / `T0_640` vs `Sniper-P234` vs `Sniper-NWD` or COCO pretrained model) and boundary unit tests (tied scores, cross-box competition, top-500 truncation).

### 3.2 Equal-VRAM Comparison Against Sequential Batch-1 SAHI (Section 4.2 — Stage 3 GPU)
- Pre-specify a shared attainable GPU memory ceiling (e.g., `<= 512 MiB` reserved VRAM on RTX 5060 8 GiB, measured in isolated spawned CUDA processes reporting `allocated`, `reserved`, `device_used`, and host RSS RAM!).
- Compare under **identical detector weights** (`T0_640` for same-detector window-strategy control) AND **best available full pipeline** (`T0_640` Scout + `Sniper-P234`/`Sniper-NWD`):
  1. `Full-Dense` feasible inputs (`Full-1024`, `Full-1280`, `Full-2560` as VRAM permits)
  2. `Sequential-SAHI (batch=1, 640×640, overlap=0.2)` — strict buffer reuse, verifying low peak VRAM!
  3. `Fixed-Grid Equal-K` (uniform grid capped at same window budget $K$)
  4. `PX Scout + P3-Prior + Canvas Packing` (fixed $K$ and dynamic budget, with `NMS`, `WBF`, `Old CTCF`, `CTCF-Confirm`, `CTCF-Confirm+Soft`)
- Report: isolated peak `allocated`/`reserved` VRAM, host RAM scaling with resolution, target coverage, mean windows $K$, source-pixel fraction processed, `All AP`, `Tiny AP`, `Tiny Recall@0.25`, `Iso-FP Recall`, `FP/img`, stage-by-stage latency breakdown (`decode/read`, `Scout`, `select`, `pack`, `Sniper`, `remap`, `fusion`, `total` median & P90), and VRAM-budget violation rate.

### 3.3 Statistical Inference
- Paired image/scene-level bootstrap (`B = 2,000` resamples) for AP differences and P90 latency differences (`P90(A) - P90(B)`), with explicit small-sample caveats on sparse strata (`>=6000 px`, `n=19` / `6` vehicle-bearing).

---

## Amendment Log
- *2026-12-07 (v1.0)*: Initial freeze prior to running PX causality replay and native DOTA equal-VRAM benchmark.
