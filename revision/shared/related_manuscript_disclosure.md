# Related Manuscript Status & Independence Disclosure (`revision/shared/related_manuscript_disclosure.md`)

- **Updated**: 2026-12-07
- **Author**: Haoxuan Yang (杨皓轩), Xidian University (西安电子科技大学)

## 1. Known Prior Submission / Public Release Status (from Repository Inspection)

| Item | Observed Repository Evidence | Status |
|---|---|---|
| Prior journal submissions | `journal_submission/10_Submission_Materials/Cover_Letter_IEEE_JSTARS.md` & `Cover_Letter_JRTIP.md` contain unreplaced `[Corresponding Author Name]` placeholders and explicit instruction *"Do not submit without explicit author approval."* | **Not submitted per local artifacts — AUTHOR TO CONFIRM** |
| Preprints (arXiv / TechRxiv) | No arXiv ID, TechRxiv ID, or DOI recorded anywhere in repo. | **Unknown / None recorded — AUTHOR TO CONFIRM** |
| Public repository | Local `.git` remote exists (`origin/main`), visibility unknown; `Highlights_and_Declarations.md` has placeholder `[Repository URL]`. | **AUTHOR TO CONFIRM before submission** |
| Prior review decisions | `journal_submission/07_Reviewer_Report.md` is an internal simulated review, not an external journal decision. | **No external review recorded — AUTHOR TO CONFIRM** |
| Merged draft archive | `journal_submission/06_Revised_Paper/main.pdf` (13p) + `supplementary.pdf` (16p) remain archived strictly internally. | **Internal archive only (never submitted concurrently)** |

> **Policy Rule (Section 5.2)**: If the earlier merged draft is currently under review anywhere, neither split manuscript may be submitted concurrently without formal withdrawal/disclosure. Never fabricate DOIs, submission IDs, or acceptance statuses for a companion manuscript.

---

## 2. Draft English Related-Work / Companion-Origin Disclosures (for Cover Letters & Manuscripts)

### For Paper 1 (`Map-YOLO-DS`, IEEE TCSVT)
> **Relation to Companion Research Effort (Author to Confirm Exact Citation/Status Before Submission):** This study originated within the broader Map-YOLO research codebase investigating compute- and memory-efficient aerial tiny-object detection on shared public benchmarks (VisDrone2019-DET) using a common YOLO26n backbone, scene-disjoint data-split manifest, and evaluation harness. A separate, independent line of work (*Map-YOLO-PX*, targeting memory-bounded pixel-level selective reinspection and cross-view fusion on large native remote sensing imagery) shares only the public dataset splits, pretrained `T0_640` initializer, and evaluation utilities. All technical contributions, ablations, controlled 35-epoch equal-compute dense comparisons, bottleneck diagnostics, and conclusions in this manuscript belong exclusively to single-backbone dual-scale block-sparse feature extraction (`Map-YOLO-DS`) and stand completely independently of pixel-level reinspection.

### For Paper 2 (`Map-YOLO-PX`, IEEE JSTARS)
> **Relation to Companion Research Effort (Author to Confirm Exact Citation/Status Before Submission):** This study shares the public VisDrone2019-DET split definitions, pretrained `T0_640` YOLO26n initialization, and offline evaluation utilities with a separate, independent investigation of single-backbone block-sparse feature pyramids (*Map-YOLO-DS*, focused on matched-FLOPs efficiency on 1K–2K UAV frames). All methodological contributions in this manuscript—including four-stage reinspection loss causal diagnosis, zero-extra-forward P3 submodular window selection, gutter-isolated 2×2 canvas packing, monotonic confirmation fusion (`CTCF-Confirm`) with soft geometric refinement, and equal-VRAM evaluations against batch-1 sequential tiling on native 2K–13K DOTA-v1.0 imagery—are strictly self-contained and require no results or components from single-backbone block-sparse pyramids.

---

## 3. Draft IEEE AI-Assistance Disclosure (Template — Author to Verify & Customize)

Per IEEE PSPB Operations Manual and IEEE Author Center policy (verified 2026-12-07):
> **Acknowledgment of AI-Assisted Tools (Draft for Author Verification):** During manuscript preparation and experimental software verification, the author used AI coding and writing assistants (specify exact tool names and versions before submission) to assist with script refactoring, unit testing, statistical verification, and English language polishing in Sections I–VI. All experimental runs, numerical tables, scientific claims, citations, and final editorial decisions were independently verified and approved by the human author, who takes full responsibility for the accuracy and integrity of the work.
