# Final Map-YOLO dual-paper decision

**Submit Map-YOLO-DS to IEEE Access as a Research Article first. Submit Map-YOLO-PX to IEEE JSTARS after its own submission checks are complete.** DS has a verified offline proof set and a native IEEE Access source package awaiting compilation with the official class. [DS proof set](DS/final_integration/) · [DS native build instructions](DS/paper/ieeeaccess_template_ready/README_IEEE_ACCESS.md) · [PX final package](PX/final_integration/paper/)

## 1. Does DS retain value near equal compute and at equal false positives?

**Yes, for tiny objects in the seed-42 VisDrone experiment.** At 8.137 GFLOPs, DS-Rank M=5 is bracketed by Dense 992 (8.017) and Dense 1024 (8.284). Using the epoch-35 last EMA and shared post-hoc FP budgets of 7.982 and 5.425 tiny FP per image, DS-Rank improves both tiny metrics against both controls. Best EMA is reported as a sensitivity analysis. [Controlled evaluations](DS/results/controlled_eval/) · [Paired intervals](DS/results/paired_stats/paired_ap_all_controlled.json)

| Comparator | Official-val Tiny AP gain [95% CI] | Test-dev Tiny AP gain [95% CI] | Official-val iso-FP recall gain | Test-dev iso-FP recall gain |
| --- | ---: | ---: | ---: | ---: |
| Dense 992 static | +2.812 pp [2.050, 3.690] | +0.920 pp [0.521, 2.225] | +3.906 pp | +2.383 pp |
| Dense 1024 static | +2.249 pp [1.634, 2.988] | +0.521 pp [0.077, 1.600] | +2.969 pp | +1.861 pp |

DS has lower All AP than both controls on test-dev. Dense 1280 at 13.340 GFLOPs leads all tested DS budgets on both tiny metrics and All AP. The five-tile DS uses 39.0% fewer counted FLOPs at the same input shape as Dense 1280. Both reserve 168 MiB, while DS has higher GPU forward P90 (3.086 vs 2.795 ms). Dense 992 reserves 144 MiB and reaches 2.031 ms. The paper's trade-off is tiny accuracy at a bounded arithmetic budget, with measured latency and memory costs. [Resource screen](DS/results/equal_compute_screen/resource_and_timing_screen.csv)

The largest loss occurs after tile selection. Among tiny misses at M=5, 10,320 of 11,945 on official validation and 21,952 of 30,154 on test-dev were already inside selected tiles. Conditional recall within selected tiles was 44.98% and 38.64%, respectively. Low-score and wrong-class matches account for 65.5% and 47.9% of selected misses. The same-weight counterfactual reranker improves validation Tiny AP by 0.25 pp. [Target audits](DS/results/bottleneck_audit/) · [Counterfactual pilot](DS/results/marginal_gain_pilot/)

The external VisDrone comparison adds five YOLO26 checkpoints under their recorded recipes and input shapes. The three qualitative cases show DS-only tiny matches alongside low-score and wrong-class candidates inside the selected tiles. The paper discloses pre-freeze inspection of aggregate benchmark scores and specifies zero image or scene overlap between the formal decision splits and the reporting splits. [External comparison](DS/results/external_baselines/external_baselines_summary.csv) · [Qualitative case records](DS/results/qualitative/qualitative_scenes.json)

## 2. What does PX buy on native large images, and what does Confirm independently improve?

**The same-weight Scout saves time under the shared 512 MiB reserve filter and loses accuracy against sequential tiling.** On 243 native DOTA-v1.0 images, Scout-1024 (T0, 12-window cap) and batch-one sequential SAHI-640 (T0) reserve 384 and 94 MiB, respectively. Scout reduces compute P90 from 883.4 to 155.4 ms (5.69×) and end-to-end P90 from 931.1 to 202.8 ms (4.59×). The paired compute-P90 difference is −728.1 ms (95% CI [−787.3, −621.1]). Tiny AP falls from 4.31% to 3.47%, and tiny recall from 64.98% to 52.40%, corresponding to 284 versus 386 misses out of 811 targets. All three hierarchical variants peak at 576 MiB and exceed the filter on 23 images. [Native summary](PX/results/native_dota_equal_vram/native_dota_summary.csv) · [Paired timing intervals](PX/results/native_dota_equal_vram/paired_latency_ci.json)

**Unrefined Confirm changes score ordering while preserving original matches under the tested working-point and match-order conditions.** The VisDrone factorial reports zero original matches lost with confirmation alone. In its five regimes, Tiny AP50 rises by 0.13–0.41 pp, while strict Tiny AP changes by −0.21 to +0.05 pp using the displayed values. The YOLO26s repeat preserves all 3,429 Scout matches with unrefined Confirm. Soft coordinate refinement can lose matches, and both native-DOTA Confirm and Old CTCF rows have refinement active. The causal C-8 blocking intervention, which rescues 1,155 exact IDs, is a separate replay result. [PX factorial and preservation conditions](PX/final_integration/paper/main.tex) · [C-8 replay](PX/results/fusion_causality_replay/replay_official_val_C8.json) · [Second-detector evaluation](PX/results/second_detector_yolo26s/)

## 3. Can the papers stand independently, and which should go first?

| Paper | Independent contribution | Largest remaining evidence limitation | Submission readiness |
| --- | --- | --- | --- |
| DS → IEEE Access (Research Article) | Internal shared-backbone dual-scale block sparsity, fixed-shape compute controls, and gate-to-detection diagnosis | One training seed. Scene intervals quantify sampling variation for these checkpoints. They cannot establish training-seed or hardware robustness. | Experiment-complete for the single-seed scope. Submit first after the native build and author review. |
| PX → IEEE JSTARS | External pixel-level reinspection, protected box re-ranking, and a native large-image comparison with sequential tiling | Zero-shot vehicle-only native transfer and limited cross-detector generalization. The saved native benchmark supports paired timing but lacks predictions for paired AP and exact native preservation. | Experiment-complete for the reported scope. Submit second after the author checklist. |

Both studies use overlapping public benchmark infrastructure and common model provenance. Their primary methods, controls, figures, and conclusions stand independently. The DS paper leads with a directly measured seed-42 improvement over two static controls and a hardware trade-off. The PX paper follows with a remote-sensing evaluation whose speed–recall trade-off and preservation conditions can be assessed independently. Retain the merged draft as the historical record. [Overlap ledger](shared/overlap.csv) · [Companion disclosure](shared/related_manuscript_disclosure.md) · [DS readiness](DS/final_integration/readiness.md) · [PX readiness](PX/final_integration/readiness.md)

### Pre-submission checklist

- For DS, build the paper with the official IEEE Access template and review the matching PDF and sources. Confirm the final AI disclosure scope and related-manuscript history before upload. The eight keywords, no-external-funding statement, correspondence details and biography are present. [Native DS instructions](DS/paper/ieeeaccess_template_ready/README_IEEE_ACCESS.md) · [IEEE Access guidance](https://ieeeaccess.ieee.org/authors/submission-guidelines/)
- For PX, complete the existing author and submission checklist, including preprint and companion history and the applicable JSTARS open-access arrangements. [PX readiness](PX/final_integration/readiness.md)


### Follow-up experiments

- **DS** — Extend the matched Dense 992, Dense 1280, and DS-Rank comparisons to seeds 43 and 44. Then report within-seed scene uncertainty and between-seed spread. Independent sparse-detector and cross-dataset checks remain future work. [DS protocol](DS/protocol.md) · [Training and evaluation commands](DS/run_manifest.csv)
- **PX** — Retain native per-image predictions and exact match IDs for AP intervals and a separately evaluated unrefined Confirm condition. Measure host RSS with a supported backend and complete historical SCAHI source reconciliation. [PX protocol](PX/protocol.md) · [Run commands](PX/run_manifest.csv)

The frozen DS CPU analyses can be reproduced from the repository root.

```powershell
python -B revision/DS/scripts/bootstrap_ds_controlled.py --workers 4
python -B revision/DS/scripts/plot_ds_controlled_results.py
```
