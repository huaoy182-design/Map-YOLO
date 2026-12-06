# Research Highlights, Author Statements & Reproducibility Checklist (Final Edition)

## 1. Research Highlights (5 Concise Bullets, ≤ 85 Characters / Core Finding Style)
- **Diagnostic Waterfall**: Traces 86.3% of legacy aerial fusion losses to subthreshold Ghost-Box Suicide.
- **P234 + Decoupled NWD-TAL**: 1.74M stride-4 Sniper raises tiny recall +1.79–2.11 pp at +0.10 ms.
- **CTCF-Refine v2 & CalibNet**: Cuts lost Scout matches 74–79%; 129-param MLP transfers zero-shot.
- **Active-Vision Dynamic Budget**: Beats fixed K=4 at lower compute (E[K]=3.89) and hits 50.9% val recall.
- **4K–8K O(1) VRAM & Rigor**: Avoids 8K OOM at 62.5 MiB VRAM; backed by 2,000-draw scene bootstrap CIs.

---

## 2. Mandatory Journal Declarations (Template Ready for Author Fill-In)

### Author Contributions (CRediT Taxonomy)
- `[Author 1]`: Conceptualization, Methodology, Software, Validation, Formal Analysis, Investigation, Data Curation, Writing – Original Draft, Visualization.
- `[Author 2]`: Supervision, Writing – Review & Editing, Funding Acquisition. *(Adjust to actual co-author list.)*

### Funding
- `[Specify grant numbers or state: "This research received no external funding."]`

### Competing Interests
- The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

### Data and Code Availability
- Publicly available datasets analyzed in this study: VisDrone2019-DET (`https://github.com/VisDrone/VisDrone-Dataset`) and DOTA-v1.0 (`https://captain-whu.github.io/DOTA/`).
- Source code, frozen SHA-256 split manifests, evaluation scripts, and automated unit tests (262 tests passing across v1/v2/v3 modules) are archived in the Map-YOLO repository and will be publicly released at `[Repository URL]` upon publication.

---

## 3. Reproducibility & Integrity Checklist
- [x] **Scene-Disjoint Data Isolation**: Train union, `clean_100` calibration (26 scenes), `official_val` (76 scenes), and `VisDrone-test-dev` (61 scenes) verified with zero filename/scene overlap via SHA-256 lock manifests.
- [x] **Zero Test-Set Tuning**: `test-dev` (1,610 images) and DOTA-v1.0 (57 native + 12 stitched 6K–8K scenes) evaluated strictly under frozen checkpoints and `clean_100`-calibrated fusion/refinement/dynamic-budget parameters.
- [x] **Statistical Uncertainty**: 2,000 paired scene-level bootstrap resamples (`seed = 42`) reported with 95% percentile CIs and two-sided $p$-values.
- [x] **External Method Comparisons**: Both published VisDrone literature context (`ClusDet`, `DMNet`, `UFPMP-Det`, `Focus-and-Detect`, `QueryDet`, `CEASC`, `CZDet`, `YOLC`, `ESOD`) and controlled same-backbone algorithmic mechanism controls (`SAHI-Grid4`, `Density-CC`, `Box-Cluster`, `IBS`) reported transparently.
- [x] **Transparent Operational Boundaries**: Statistical parity vs. `T0_1280@1280` on VisDrone, 512-px Scout Nyquist limit at 15.6× downsampling on 6K–8K scenes, single-GPU (RTX 5060 8 GiB, no physical Jetson Orin), and 6 real failure cases are all explicitly reported.
