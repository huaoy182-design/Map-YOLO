# Map-YOLO-PX readiness review for IEEE JSTARS

**Submission status, 8 December 2026. Paper 2 is 100% experiment-complete.** The final manuscript reports the native DOTA-v1.0 benchmark, the VisDrone fusion replay, and the completed YOLO26s validation. Main and supplement contain zero `\tbd` markers. The corresponding author email is confirmed as `huaoy182@gmail.com`. The only submission decision pending is author confirmation of the `[AUTHOR_TO_CONFIRM: ...]` metadata in the manuscript and cover letter. [Main manuscript](paper/main.tex) · [Frozen protocol](../protocol.md) · [Run ledger](run_manifest.csv)

The offline Tectonic builds passed for the manuscript, supplement, and cover letter. The abstract has 220 words in one paragraph. All three logs have zero errors, undefined references or citations, and overfull hboxes. Windows write restrictions prevented publication of the verified main source and readiness report to their original paths. [Build logs](paper/) · [Revision summary](revision_summary.md)

## Simulated editor desk screen

The native results apply to zero-shot, vehicle-only horizontal-box detection. With a shared T0_640 checkpoint, Scout-1024 and sequential SAHI meet the 512 MiB reserved-memory filter at 384 and 94 MiB, respectively. Scout compute P90 is 155.4 ms versus 883.4 ms, with Tiny AP of 3.47% versus 4.31% and recall of 52.40% versus 64.98%. The figure reports both accuracy metrics across feasible and over-budget configurations. [Native benchmark section](paper/main.tex) · [Frontier](paper/figures/fig_px_native_dota_frontier.pdf)

Three DOTA regimes appear in the evidence. The historical 57-image native transfer has a different cohort and execution protocol. The 12 synthetic mosaics use 48 native sources, of which 17 also occur in the 57-image set. The expanded native cohort includes empty scenes and uses the common-limit protocol. The first two regimes provide contextual evidence and stress measurements. Author confirmation of the earlier merged draft's status and review of the related-manuscript disclosure remain due before submission. [Experiment ledger](../../shared/evidence.csv) · [Split audit](../../shared/data_and_split_audit.json) · [Disclosure record](../../shared/related_manuscript_disclosure.md)

## Technical reviewer 1 — native-imagery benchmark

The same-weight Scout misses 386 of 811 tiny targets versus 284 for sequential SAHI. Against the 12-window fixed-grid control, semantic selection increases tiny coverage from 54.75% to 79.78% and adds 14.1 ms to compute P90. On the 198 vehicle-empty images, tiny false positives per image are 31.41 for fixed grid, 36.19 for Scout, and 44.41 for SAHI. [Native summary](../results/native_dota_equal_vram/native_dota_summary.csv)

The hierarchical pipeline peaks at 576 MiB reserved, with 23 of 243 images above the common filter in each fusion variant. At ≥6,000 px, hierarchical Confirm has 462.0 ms compute P90, 11.8 mean windows, and 48.58 tiny false positives per image. Sequential SAHI has 1,415.5 ms, 104.6 tiles, and 133.11 tiny false positives per image. Recall is 4.85% versus 23.30%. The ≥4,000 and ≥6,000 cohorts contain 127 and 19 images, with six vehicle-bearing images in the latter. [Native summary](../results/native_dota_equal_vram/native_dota_summary.csv) · [Native supplement](paper/supplement.tex)

The evaluator measures exceedance after execution. Its 2,916 per-image records cover 243 identical filenames per method. All current and peak host RSS entries use the zero fallback, so host memory remains unmeasured. The saved records support paired latency intervals. Native paired AP and lost-ID analysis require a prediction or match cache. [Native evaluator](../scripts/eval_px_native_dota_equal_vram.py) · [Per-image measurements](../results/native_dota_equal_vram/native_dota_per_image.csv) · [Paired timing intervals](../results/native_dota_equal_vram/paired_latency_ci.json)

## Technical reviewer 2 — fusion and transfer

The same-candidate replay provides the strongest independent evidence. At C-8, 1,225 of 1,463 legacy losses implicate subthreshold base boxes. Disabling their blocking rescues 1,155 exact lost IDs and raises total recoveries from 2,201 to 3,354, a net gain of 1,153. At C-4, the corresponding attribution is 890 of 1,057, with 847 exact lost IDs rescued. At C-8, standard NMS achieves 8.67% All AP and 4.30% Tiny AP with 58 original matches lost. WBF reaches 4.51% Tiny AP with 522 lost. Old CTCF M3 reaches the highest All AP, 9.25%, with 4.13% Tiny AP and zero lost in this replay. These are meaningful trade-offs, and every competing method uses the same available candidate boxes within a budget. [C-8 replay](../results/fusion_causality_replay/replay_official_val_C8.json) · [C-4 replay](../results/fusion_causality_replay/replay_official_val_C4.json)

Isolate the effect of Confirm from Old CTCF and from the match-order ceiling. On C-8, Old+ceiling and Confirm+ceiling both recover 2,453 targets and preserve all base matches. Confirm changes All AP from 9.17% to 9.13% and Tiny AP from 4.03% to 3.97%. The archived VisDrone factorial reports unchanged recovery and zero lost for unrefined Confirm, Tiny AP50 gains with losses in stricter official-validation Tiny AP, and 8–15 losses when coordinates are refined. Treat zero loss as a working-point property conditional on the theorem's fixed-geometry, matching, tie and cap assumptions. Match counts alone leave exact lost-ID identity and causal attribution to the underlying traces. The native driver currently sends both Old and Confirm through `CTCF_Refine_v2`, so that branch measures confirmation conditional on refinement. An unrefined native comparison and exact lost IDs are needed for a native preservation claim. [C-8 replay](../results/fusion_causality_replay/replay_official_val_C8.json) · [VisDrone factorial and theorem](paper/main.tex) · [Native evaluator](../scripts/eval_px_native_dota_equal_vram.py)

The YOLO26s evaluation confirms the positive Confirm × Refine interaction within CTCF on 548 VisDrone `official_val` images. Unrefined Confirm loses zero original Scout tiny matches, and both refined variants lose seven. NMS and WBF achieve higher All and Tiny AP than every CTCF variant, with 81 and 603 original matches lost. The comparison documents a limit to calibration transfer with these detector outputs. The historical SCAHI table remains draft-reported because the original per-image records, exact positive loss counts, and command/checkpoint lineage are unavailable in this snapshot. [YOLO26s results](../results/second_detector_yolo26s/yolo26s_px_official_val.csv) · [Run ledger](run_manifest.csv)

## Three strongest reasons for rejection

| Rank | Likely objection | Feasible response and residual risk |
| --- | --- | --- |
| 1 | Sequential tiling retains more tiny targets at lower reserved memory. All hierarchical methods exceed the 512 MiB filter. | The native frontier reports the latency savings, recall costs, and budget exceedance. The result supports selective reinspection when latency is the main constraint. [Native results](paper/main.tex) |
| 2 | The preservation and AP claims conflate confirmation, protection, and refinement. Stronger same-candidate or dense-input fusers can win. | Report the full Old/Confirm × geometry factorial with exact IDs, instrument cap and tie exceptions, include feasible NMS/WBF/SCAHI baselines, and keep the theorem's assumptions explicit. The usefulness of preserving Scout matches will depend on the application. [Replay sources](../results/fusion_causality_replay) · [Fusion results](paper/main.tex) |
| 3 | Cross-detector AP rankings change, and the native ≥6,000 px sample is sparse. | YOLO26s confirms match retention and the positive AP interaction within CTCF. The higher AP of NMS and WBF limits the transfer claim. Image-paired intervals quantify native timing uncertainty. [Paired timing intervals](../results/native_dota_equal_vram/paired_latency_ci.json) · [YOLO26s results](../results/second_detector_yolo26s/yolo26s_px_official_val.json) |

## Evidence and queue checklist

| Status | Item | Evidence or acceptance check |
| --- | --- | --- |
| Verified | Native DOTA-v1.0 inventory and overlap | 458 native images, 165 vehicle-bearing and 293 empty. 243 max-side ≥2,048, 127 ≥4,000, and 19 ≥6,000. Native and stitched overlap is recorded by filename. [Manifest](../../shared/native_dota_manifest.csv) |
| Verified | Exact C-4 and C-8 replay | Summary JSONs, per-ID loss traces, and same-candidate fuser CSVs are present. C-8 recovery set counts distinguish rescued IDs from net change. [Replay directory](../results/fusion_causality_replay) |
| Verified in replay | Confirm versus Old with protection | C-8 unrefined Confirm preserves the counts and slightly reduces both AP measures versus Old+ceiling. Both refined C-8 variants lose three original matches. [C-8 replay](../results/fusion_causality_replay/replay_official_val_C8.json) |
| Archive-backed | Broader VisDrone Confirm/refine factorial | Main and supplement report the holdout comparisons. Preserve split, specialist, and budget labels and link source per-ID records for the final figure and exact loss claim. [Archive ledger, EV-PX-03](../../shared/evidence.csv) · [Supplement](paper/supplement.tex) |
| Archive-backed | Native 57-image transfer and stitched 6K–8K stress | Historical evidence identifies Full-SAHI as the stronger Tiny AP reference in the 57-image slice. The mosaics characterize execution on artificial large arrays. [Archive ledger, EV-PX-04 and EV-PX-05](../../shared/evidence.csv) |
| Draft-reported | SCAHI-f13 and strong-specialist same-window table | The table reports AP. Raw results, exact positive `Lost` counts, and command/checkpoint lineage are unavailable in the current archive. [Draft comparison](paper/main.tex) · [Run ledger](run_manifest.csv) |
| Completed | Native DOTA batch-one comparison under a common VRAM filter | 12 methods, 243 images per method, and 96 summary rows. Both timing scopes, memory exceedance, and empty-scene results are reported. [Run ledger](run_manifest.csv) · [Native supplement](paper/supplement.tex) |
| Completed | Native paired compute P90 intervals | Both PX Confirm comparisons against sequential T0_640 SAHI across the three requested cohorts, with 2,000 paired image draws per comparison. [Paired timing intervals](../results/native_dota_equal_vram/paired_latency_ci.json) |
| Unavailable from saved run | Host RSS, paired AP, and native match-ID evidence | RSS recorded the fallback value. Paired AP and native match retention require saved predictions or match traces. [Per-image measurements](../results/native_dota_equal_vram/native_dota_per_image.csv) |
| Completed | YOLO26s transfer assessment | Seven `official_val` rows agree across CSV and JSON, and the recorded checkpoint digest matches `last.pt`. [YOLO26s exports](../results/second_detector_yolo26s/) · [Run ledger](run_manifest.csv) |

## Self-review before release

| Dimension | Assessment |
| --- | --- |
| Contribution | PX's selection, packing, candidate-level replay, and protected confirmation can be evaluated independently of the DS architecture. |
| Writing clarity | The abstract, native table and figure, and conclusion report the shared filter, absolute latency and recall, and the hierarchical reserve. |
| Experimental strength | Exact code-level VisDrone mechanism findings and paired native latency measurements are available. Native paired AP requires prediction caches. |
| Evaluation completeness | The native timing frontier, paired timing analysis, and seven-method detector transfer assessment are complete. Unavailable host RSS and historical SCAHI provenance remain evidence limitations. |
| Method soundness | A fixed detector workspace is compatible with growing host decode and candidate costs. Protection and refinement have distinct effects on base matches. |
