# Cover Letter — IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS)

> **Usage Note**: Replace `[Corresponding Author Name]`, `[Affiliation]`, `[Email]`, and `[Repository URL]` before manual submission. Do not submit without explicit author approval.

---

**To:** Editor-in-Chief and Associate Editors  
**Journal:** *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS)*  
**Subject:** Submission of Original Research Manuscript — *"Map-YOLO: Diagnostic-Driven Budgeted Reinspection for Real-Time Aerial Tiny-Object Detection"*

Dear Editor-in-Chief,

We respectfully submit our original research manuscript titled **"Map-YOLO: Diagnostic-Driven Budgeted Reinspection for Real-Time Aerial Tiny-Object Detection"** for consideration for publication in *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (IEEE JSTARS)*.

Detecting tiny objects in high-resolution unmanned aerial vehicle (UAV) and satellite imagery under strict latency and compute budgets remains a central challenge in applied remote sensing. Uniform slicing approaches (such as SAHI) incur substantial computational overhead on background tiles, whereas aggressive global downsampling erases pixel-level evidence for sub-12-pixel objects. Moreover, existing coarse-to-fine reinspection pipelines often suffer from unquantified post-crop fusion losses and desktop/edge GPU kernel-launch bottlenecks that undermine wall-clock speedups.

In this manuscript, we present a diagnostic-driven, fixed-budget reinspection framework (**Map-YOLO**) grounded in four verifiable contributions:
1. **Four-Stage Loss Waterfall & Ghost-Box Suicide Diagnosis**: We trace reinspection losses across coverage, crop localization, working-point recognition, and fusion, demonstrating that 86.3% of legacy fusion losses in our Stage-3 audit stem from subthreshold first-pass boxes suppressing valid crop detections. We introduce Coverage- and Truncation-Calibrated Fusion (**CTCF**), which raises Stage-3 tiny $\mathrm{AP}_{50:95}$ by 48.8%–55.4% without retraining while preserving all matched first-pass tiny targets (`lost = 0`), and we analyze **CTCF-Refine** to establish the exact geometric trade-off between box-coordinate refinement and zero-loss retention.
2. **Zero-Extra-Forward P3 Submodular Allocation, 2×2 Gutter-Isolated Packing, and Sniper-NWD**: By reusing the Scout's stride-8 objectness field, Map-YOLO lifts four-window missed-target coverage from 39.74% to 87.02% without an extra forward pass. A controlled $2\times 2$ decomposition demonstrates a super-additive interaction of $+1.92$ to $+2.22\text{ pp}$ between P3 selection and $1.45\times$ mosaic zoom, while a matched Sniper-CIoU ablation isolates $+0.37$ to $+0.49\text{ pp}$ tiny $\mathrm{AP}_{50:95}$ specifically from pixel-space NWD loss.
3. **Controlled $2\times 2\times 5$ Factorial, Scene-Level Bootstrap Uncertainty, and Real-Time Static Execution**: Evaluated across VisDrone2019-DET official validation (548 images, 76 scenes) and a strictly frozen zero-leakage `test-dev` split (1,610 images, 61 scenes) with 2,000 paired scene-level bootstrap resamples, we honestly delineate where budgeted reinspection achieves statistical parity with resolution-matched full-image 1280 inference, where it outperforms full-grid slicing at 51%–61% lower compute, and how multi-shape CUDA Graph replay achieves 0.00 numerical discrepancy and 23.04–26.59 ms end-to-end P90 latency.
4. **Cross-Dataset Resolution-Stratified Transfer (DOTA-v1.0 1.6K–4.5K), Robustness, and Failure Analysis**: We evaluate zero-shot transfer across DOTA resolution strata (showing how full-1280 recall collapses on 2.5K–4.5K frames while fixed-budget reinspection maintains higher recall at $6.44\times$ lower compute than full slicing), report complex-environment robustness across seven synthetic corruptions and natural low-light/occlusion conditions, and present six real failure modes defining clear operational boundaries.

We confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. All authors have approved the manuscript and agree with its submission to *IEEE JSTARS*. Code, frozen configuration manifests, and evaluation logs will be made publicly available upon acceptance at `[Repository URL]`.

Thank you for your time and consideration.

Sincerely,  
`[Corresponding Author Name]`  
`[Department, Institution]`  
`[Email Address]`
