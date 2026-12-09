# Shared Repository, Manuscript & Integrity Audit (`revision/shared/audit.md`)

- **Audit Date**: 2026-12-07
- **Author / Affiliation**: Haoxuan Yang (杨皓轩), Xidian University (西安电子科技大学)
- **Reference Merged Draft**: `journal_submission/06_Revised_Paper/main.pdf` (13 pages) + `supplementary.pdf` (16 pages), titled *Map-YOLO: Regime-Adaptive Block-Sparse Pyramid and Calibrated Reinspection for Aerial Tiny-Object Detection* (archived untouched).
- **Evidence Backing**: `revision/shared/data_and_split_audit.json`, `revision/shared/native_dota_manifest.csv`, `revision/shared/evidence.csv`, `revision/shared/overlap.csv`, and `journal_submission/06_Revised_Paper/CLAIM_EVIDENCE_AND_SELF_REVIEW.md`.

---

## 1. Repository & Manuscript Version Audit

1. **Reference Manuscript Identification**:
   - `journal_submission/06_Revised_Paper/` is the latest frozen merged manuscript (13p main + 16p supplement, compiled cleanly with `.tools/tectonic/tectonic.exe`, 0 undefined refs/citations).
   - `paper/main.tex` is an earlier standalone draft; `journal_submission/06_Revised_Paper_23p_archive/` and `06_Revised_Paper_v5_13p_archive/` are historical archives. None are overwritten.
   - `journal_submission/06_Revised_Paper/figures/fig11_v2_unified_system.pdf` is an orphaned legacy asset from an older stitched-DOTA protocol — **Dropped**.
2. **Related Manuscript / Submission Status (Section 5.2)**:
   - `journal_submission/10_Submission_Materials/` contains placeholder cover letter templates (`Cover_Letter_IEEE_JSTARS.md`, `Cover_Letter_JRTIP.md`) and `Highlights_and_Declarations.md` stating *"Do not submit without explicit author approval"* and *"not under consideration elsewhere"*.
   - **Author-to-Confirm Items**: Actual prior submission history, arXiv preprint posting status, public GitHub release status, co-authors (if any), corresponding email, ORCID, and grant/funding disclosures remain **pending explicit author confirmation** and are never stated as confirmed.
3. **Claims Removed or Scoped Down**:
   - **Unimplemented DS/PX Automatic Switching**: `main.tex:36`, `sections/03_method.tex:4-11` ("dispatches"), and unified figures implied automatic regime switching, whereas `Algorithm 1` takes caller-supplied mode and no automated switching policy/crossover was implemented or measured. Removed from both independent manuscripts; existing routing artifacts remain archived only.
   - **Unconditional "Guaranteed" / "Resolves" Language**: Scoped strictly to verified pre-cap/pre-matching conditions for unrefined `CTCF-Confirm` (`Lost = 0` across 8 held-out VisDrone combinations). Soft refinement (`Confirm+Soft`) explicitly loses 15 validation and 11 test-dev Scout matches (same as `Old+Soft`), and is reported on separate rows.
   - **"Airborne Real-Time" / "UAV Deadline"**: Replaced with measured desktop-laptop RTX 5060 Laptop 8 GiB P90 latencies (`12.48 ms` DS M=5, `23.04–26.59 ms` PX RB7/RB8 on VisDrone; `145.5–408.5 ms` on stitched 6K–8K DOTA).
   - **Checkpoint / Protocol Mixing in Old Table I / S-XIII / S-XIV**:
     - Old Table I reported DS ListNet E35 **`last.pt` EMA** accuracy (`17.04/7.92` at M=5 on test-dev), paired with **`best.pt` EMA** latency from Table S-XIV (`12.48 ms` P90), and **`T0_640` warm-start** FLOPs/VRAM from Table S-XIII (`8.14 GF`, `168 MiB` reserved / `58.6 MiB` allocated). In `revision/DS/`, all main-table accuracy, isolated-process VRAM, and paired timing are re-measured on unified frozen checkpoints with every source explicitly bound to an Experiment ID.
   - **Table S-IX Robustness Scope**: Verified to evaluate **Stage-4 512-px Scout-only detectors** (`T0_512`, `T6`, `T2`, `T9`, `T8`) on class-agnostic large-target recall (898 targets/condition). Strictly prohibited from being cited as DS or full PX system robustness.

---

## 2. Data Splits, Leakage & Initializer Provenance Audit

Cryptographically verified via `revision/shared/scripts/audit_splits_and_provenance.py` (`data_and_split_audit.json`):

| Dataset / Split | Images | Scenes | Exact Cross-Split Overlap | Provenance / Exposure Notes |
|---|---:|---:|---|---|
| VisDrone `train_pool` | 4,306 | 136 | 0 img / 0 scene / 0 MD5 with monitor, clean_100, val, test-dev | Sole training set for `T0_640`, `T0_1280`, `DS`, `Sniper` crops |
| VisDrone `train_monitor` | 80 | 22 | 0 img / 0 scene with all other splits | Sole checkpoint selection set (`Stage-3`, `T0_640`, `DS`, new `Dense-35e`) |
| VisDrone `clean_100` (`dev_50` + `param_50`) | 100 | 26 | 0 img / 0 scene with train_pool, monitor, val, test-dev | Calibration & screening set; **shares 8 scenes** with legacy `multires_parameters_220` (from `reserved_train`, 0 image overlap) |
| VisDrone `official_val` | 548 | 76 | 0 img / 0 scene with train/monitor/clean/test | Never used for training weights; **disclosed historical evaluation exposure** across v1–v5 architecture iterations |
| VisDrone `test-dev` | 1,610 | 61 | 0 img / 0 scene with all other splits | Prior results already read in v1–v5; **strictly frozen** against any new tuning, seed, or threshold selection |
| Native DOTA-v1.0 `val` (full) | 458 | — | 165 vehicle-bearing, 293 empty; 9,825 vehicles / 4,678 tiny | Includes **243 `>=2K`**, **127 `>=4K`**, **19 `>=6K` (up to `13383×4287`)** native images |
| Historical DOTA `57` vs Stitched `48` sources | 57 / 48 | — | **17 shared source images** | Disclosed explicitly; native and stitched evaluations strictly separated |

- **Initializer Lineage (`T0_640`, `sha256: 6b13ba07...`)**: `weights/yolo26n.pt` (COCO) -> `Stage-3 last.pt` (`a17a14d5...`, 8 epochs on `train_pilot` 1,200 imgs, val=`train_monitor` 80 imgs) -> `T0_640 last.pt` (`6b13ba07...`, 30 epochs on `train_pool` 4,306 imgs, val=`train_monitor` 80 imgs).
- **Training Recipe Discrepancy Identified (Critical DS Risk)**: Historical `T0_1280` (`c3ad3cef...`) trained only **15 epochs** (`batch=4`, `lr0=5e-4`, linear decay, Ultralytics default loss without NWD-TAL/ignore-mask), whereas `DS-Rank` (`ded30c97...`) trained **35 epochs** (`batch=8`, `lr_backbone=4e-4`, cosine decay, EMA, unified NWD-TAL + NWD-CIoU + ignore-masked BCE). Resolved in `revision/DS/` by training matched 35-epoch `Dense-1280` and `Dense-EqualCompute` under the exact same unified trainer (`train_dense_controlled.py`) while retaining legacy 15-epoch `T0_1280`.

---

## 3. Evaluator Integrity & Citation Verification Audit

### 3.1 Evaluator Unit Tests
- Existing suite: `41 passed, 18 subtests passed` (`test_evaluation.py`, `test_visdrone_metrics.py`, `test_scale_metrics.py`, `test_ctcf_fusion.py`, `test_dual_scale_sparse.py`).
- New boundary suite (`revision/shared/tests/test_evaluator_integrity.py`): **`6/6` PASSED**, explicitly validating class mapping, VisDrone ignore regions (`dropObjectsInIgr.m`), `max_det=500` cap, VisDrone 640-ref `<12px` exclusive tiny threshold vs DOTA native `<=32px` inclusive HBB area (`1,024 px^2`), empty images, duplicate boxes, tied-score competition ceilings in `CTCF-Confirm`, and base-first low-conf suppression in legacy `fuse_preserving`.

### 3.2 Bibliography Audit (Flagged References & Required Fixes)
Live verification performed on 2026-12-07 against arXiv and publisher records:

| Old Ref # | Key | Status | Verification Finding & Action |
|---|---|---|---|
| `[10]` | `wang2026vicropdet` | **Verified** | arXiv:2604.26806, Hui Wang, Hongze Li, Wei Chen, Xiaojin Zhang (2026), *ViCrop-Det: Spatial Attention Entropy Guided Cropping...* Retain where relevant (PX). |
| `[11]` | `zhou2026grain` | **Verified** | arXiv:2611.30770, Chengxuan Zhou et al. (2026), *GRAIN: Shared-Budget Complementary Re-observation...* Retain where relevant (PX). |
| `[13]` | `jocher2026yolo26` | **Verified** | arXiv:2606.03748, Glenn Jocher et al. (2026), *Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models*. Retain (Shared backbone). |
| `[14]` | `zhang2026butr` | **Verified** | arXiv:2610.33430, Yi Zhang et al. (2026), *Dynamic Query as Budgeting for Tiny Object Detection*. Retain where relevant (DS/PX). |
| `[18]` | `islam2026vgtok` | **Verified** | arXiv:2608.28706, Khayrul Islam (LLNL, 2026), *Variable-Granularity Tokenization for High-Resolution Object Detection*. Retain where relevant (DS). |
| `[34]` | `zhang2026pvcm` | **Verified** | arXiv:2612.01706, Shengwei Zhang et al. (Dec 1, 2026), *Confidence Calibration Across Tiling Configurations in Sliced Object Detection*. Retain (PX). |
| `[9]` | `suarez2026dahi` | **Verified** | *Pattern Recognition* Vol. 171, 112228 (2026), DOI `10.1016/j.patcog.2025.112228`, J. Suárez-Ramírez et al. Retain (PX). |
| `[12]` | `wang2026zoomdet` | **Verified** | arXiv:2602.07512, Tao Wang et al. (*ISPRS JPRS* 2026), *Adaptive Image Zoom-in with Bounding Box Transformation...* Retain (DS/PX). |
| `[17]` | `liu2024esod` | **Verified (update metadata)** | arXiv:2407.16424, Kai Liu et al., *IEEE TIP* (official code `alibaba/esod`). Crucial DS comparator (`ObjSeeker` + `AdaSlicer` + sparse head). |
| `[32]` | `becker2026scahi` | **Verified** | arXiv:2611.12657, Stefan Becker et al. (Fraunhofer IOSB, Nov 2026), *When Does Sliced Inference Pay Off?...* Crucial PX & DS context (resolution vs tiling!). |
| *(unused)* | `aeroyolo26_2026` | **Incomplete metadata** | Missing `author` field in `references.bib:480`! Do not cite unless full verified author list is retrieved. |
| *(new)* | `RSVDet` (IEEE TCSVT 2026) | **Verified** | *IEEE TCSVT*, Vol. 36, No. 4, pp. 4021–4036, 2026 (ventral visual pathway lightweight aerial detector). Cite in DS if comparing architectural paradigms. |
| *(new)* | `TGCADNet` (IEEE TCSVT 2026) | **Verified** | *IEEE TCSVT*, Vol. 36, pp. 7846–7859, 2026 (CLIP text-guided context for UAV small objects). Cite in DS if contrasting dense multimodal priors vs sparse compute. |
| Multiple | `liu2024yolc`, `cheng2023soda`, `deng2021glsan`, `du2018uavdt` | **Needs full authors** | Currently contain `and others` in `references.bib`; expand full author lists in both independent paper `.bib` files. |

---

## 4. Target Journal Policy Snapshot (Verified 2026-12-07)

- **IEEE TCSVT** (`https://ieee-cas.org/publication/tcsvt/tcsvt-manuscript-submission-guide`, `https://ieee-cas.org/tcsvt-submission-manuscript`):
  - Regular Transactions paper hard cap: **<= 14 pages** two-column IEEEtran (overlength charges start at page 12); working abstract **150–200 words** (within IEEE 100–250 guideline).
- **IEEE JSTARS** (`https://www.grss-ieee.org/publications/jstars-information-for-authors/`):
  - Fully open access (CC BY 4.0; standard APC **US \$1,800** since Jan 1, 2025 — author to verify institutional/grant coverage); single-paragraph abstract **150–250 words** without equations/tables.
- **IEEE AI Content Disclosure** (`https://journals.ieeeauthorcenter.ieee.org/become-an-ieee-journal-author/publishing-ethics/author-responsibilities/`):
  - Any AI-generated text, figures, or code must be explicitly disclosed in the Acknowledgments section naming tool, version, sections, and extent of use; human authors hold 100% responsibility. Draft disclosure templates will be provided in each paper's `paper/` folder for author verification.
