# Cover Letter — Journal of Real-Time Image Processing (JRTIP, Springer)

> **Usage Note**: Replace `[Corresponding Author Name]`, `[Affiliation]`, `[Email]`, and `[Repository URL]` before manual submission. Do not submit without explicit author approval.

---

**To:** Editors-in-Chief  
**Journal:** *Journal of Real-Time Image Processing (JRTIP)*  
**Subject:** Submission of Original Research Paper — *"Map-YOLO: Diagnostic-Driven Budgeted Reinspection for Real-Time Aerial Tiny-Object Detection"*

Dear Editors-in-Chief,

We are pleased to submit our original research article entitled **"Map-YOLO: Diagnostic-Driven Budgeted Reinspection for Real-Time Aerial Tiny-Object Detection"** for consideration in *Journal of Real-Time Image Processing*.

Real-time aerial tiny-object detection requires balancing small-target recall against strict end-to-end tail-latency budgets (such as a 35 ms P90 frame deadline). A central finding of our work is that reducing detector FLOPs alone does not guarantee real-time wall-clock latency: on a modern laptop GPU (RTX 5060), eager PyTorch forward passes for lightweight detectors exhibit an 11–13 ms kernel-launch floor, causing sequential multi-crop pipelines to miss real-time deadlines despite modest FLOP counts.

To address both execution latency and multi-view fusion degradation, we introduce **Map-YOLO**, a real-time budgeted reinspection pipeline featuring:
- **Zero-Extra-Forward P3 Submodular Window Selection** (0.26 ms extraction + 0.41 ms CPU selection), lifting four-window missed-target coverage from 39.74% to 87.02%;
- **Fixed-Shape 2×2 Gutter-Isolated Mosaic Packing & Multi-Shape CUDA Graph Replay**, eliminating the eager launch floor with 0.00 maximum numerical discrepancy and cutting end-to-end median latency from 39.07–41.65 ms down to **17.08–21.55 ms** (58.5 and 46.4 FPS end-to-end including JPEG decode; 23.04 and 26.59 ms P90 on 1,610 unseen VisDrone `test-dev` images);
- **Four-Stage Loss Waterfall Diagnosis, CTCF, and CTCF-Refine**, resolving the Ghost-Box Suicide failure mode (86.3% of legacy fusion losses) in ~1.1 ms CPU fusion time while strictly characterizing the geometric trade-off between zero-loss Scout retention (`lost = 0`) and high-IoU localization refinement;
- **Rigorous End-to-End Resource, Robustness, Uncertainty, and Failure-Mode Auditing**, including complete stage-by-stage timing, peak VRAM, processed high-resolution pixel ratios, 2,000-resample paired scene-level bootstrap 95% confidence intervals, zero-shot DOTA-v1.0 (1.6K–4.5K) resolution stratification, and six real failure cases.

Because our manuscript centers on real-time end-to-end tail-latency optimization, GPU static graph execution, and transparent accuracy–latency–retention trade-offs, we believe it is an ideal fit for *Journal of Real-Time Image Processing*.

This manuscript is original, has not been published elsewhere, and is not under review by another journal. All authors have reviewed and approved this submission.

Sincerely,  
`[Corresponding Author Name]`  
`[Department, Institution]`  
`[Email Address]`
