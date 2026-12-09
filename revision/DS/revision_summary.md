# Final revision summary for Map-YOLO-DS

The target is **IEEE Access — Research Article**. The staged IEEEtran proofs and the native IEEE Access sources contain the same manuscript content. Haoxuan Yang is the corresponding author (ORCID 0009-0008-5597-6066, `huaoy182@gmail.com`). [Main](final_integration/main.pdf) · [Supplement](final_integration/supplement.pdf) · [Cover letter](final_integration/cover_letter.pdf) · [Native template](paper/ieeeaccess_template_ready/README_IEEE_ACCESS.md)

## IEEE Access revision

- The external baseline table reports all five saved checkpoint benchmarks alongside the four controlled configurations, including both splits' All AP, All AP50, Tiny AP, and iso-FP recall. The P90 measurements use the same 30 frames with two repeats and use different trial schedules. Checkpoint, training and postprocessing provenance is documented in the supplement. [CSV](results/external_baselines/external_baselines_summary.csv) · [Protocol and JSON](results/external_baselines/external_baselines_summary.json)
- The new qualitative figure shows three official-validation scenes and the same-tile coexistence of DS-only tiny matches and low-score or wrong-class candidates. The cases are retrospective illustrations. [Figure](paper/figures/fig_ds_qualitative.pdf) · [Case records](results/qualitative/qualitative_scenes.json)
- The bibliography contains 34 cited scientific papers and one disclosed AI tool. All six RFLA authors print at Reference [12]. The author metadata, exact biography, eight keywords, disclosure, GitHub release statement, reproducibility environment table, and IEEE Access cover letter are included. [Bibliography](paper/refs_ds.bib) · [IEEE Access guidance](https://ieeeaccess.ieee.org/authors/submission-guidelines/)
- The controlled decision boundary is explicit. The benchmark splits had historical exploratory exposure. Formal architecture and hyperparameter choices, monitor-best checkpoints, and deployment thresholds used only `train_monitor` and `clean_100`, which had zero image and scene overlap with the two reporting splits. Post-hoc iso-FP and qualitative analyses use the reporting data. [Split audit](../shared/data_and_split_audit.json)

## Controlled results

- The main paper compares static Dense 992, 1024, and 1280 with DS-Rank at M=4, 5, 6, and 8 at epoch-35 last EMA. The supplement reports matched best EMA and the M=6 ablation sensitivity. The saved profiler provides 8.284 GFLOPs for Dense 1024, so the figure and tables use that value in place of 8.36. [Controlled evaluations](results/controlled_eval/) · [Resource screen](results/equal_compute_screen/resource_and_timing_screen.csv)
- At 8.137 GFLOPs, Rank M=5 improves Tiny AP against Dense 992 by 2.812 and 0.920 pp on official validation and test-dev, respectively. Against Dense 1024, the gains are 2.249 and 0.521 pp. Iso-FP recall improves on both splits against both controls. Full-resolution Dense 1280 leads all evaluated DS budgets on All AP and both tiny metrics. Its 15/25/35 trajectory is available on official validation, with E35 measured on test-dev. [Figure PDF](paper/figures/fig_ds_controlled_results.pdf) · [Figure PNG](paper/figures/fig_ds_controlled_results.png) · [Plot script](scripts/plot_ds_controlled_results.py)
- Rank M=5 leads iso-FP recall against all three retrains. Test-dev Tiny AP is higher by 0.015 pp for Binary and 0.075 pp for NoDisjoint. Binary and Count+BCE lead Rank in All AP on both reporting splits. The ablation table reports the variant-minus-Rank Tiny AP delta with signs.
- The six matched comparisons use 2,000 paired scene draws per split, EMA rule, and AP band. The 48 rows cover All AP and Tiny AP and reproduce the archived best-EMA Dense 992 intervals at the stored precision. The CIs quantify scene sampling at fixed seed-42 weights. [Paired JSON](results/paired_stats/paired_ap_all_controlled.json) · [Paired CSV](results/paired_stats/paired_ap_all_controlled.csv) · [Bootstrap script](scripts/bootstrap_ds_controlled.py)
- Verified manifests, training bundle content, and checkpoint hashes cover the five NVIDIA L4 (22 GiB) controls. All detector evaluations and profiling measurements were recorded on one local RTX 5060 Laptop GPU. This integration used CPU only. Seed replication remains follow-up work. [Run ledger](run_manifest.csv)

## Offline build and sync

Tectonic 0.15.0 used the existing cached bundle with `-C`. All three PDFs were rendered and reviewed. The main manuscript has 12 pages, the supplement 4, and the cover letter 1. Final output has zero TeX errors, unresolved references or citations, overfull horizontal boxes, or editorial placeholders. Non-fatal underfull-box and offline font-substitution messages remain in the logs. The matched article source and bibliography for the official class are in the native template folder. Native compilation requires IEEE's class and companion files. [Verified proofs and logs](final_integration/) · [Template instructions](paper/ieeeaccess_template_ready/README_IEEE_ACCESS.md)

Windows denied direct writes to the canonical main source, DS readiness report and root decision. Use the staged main and its matching proofs until the coordinator can sync all of the following files. The canonical supplement and cover letter have been updated.

| Staged path under `revision/` | Canonical destination under `revision/` |
| --- | --- |
| `DS/final_integration/main.tex` | `DS/paper/main.tex` |
| `DS/final_integration/main.pdf` | `DS/paper/main.pdf` |
| `DS/final_integration/main.log` | `DS/paper/main.log` |
| `DS/final_integration/main.blg` | `DS/paper/main.blg` |
| `DS/final_integration/readiness.md` | `DS/readiness.md` |
| `decision.final.md` | `decision.md` |

[Readiness](final_integration/readiness.md) · [Author notes](author_notes_zh.md) · [Final decision](../decision.final.md)
