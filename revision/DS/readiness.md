# Map-YOLO-DS readiness for IEEE Access

**Article type** Research Article. The CPU-only revision and offline proof checks are complete. The native IEEE Access source is ready to build with the official class and assets. [Offline package](main.pdf) · [Supplement](supplement.pdf) · [Cover letter](cover_letter.pdf) · [Native template workflow](../paper/ieeeaccess_template_ready/README_IEEE_ACCESS.md)

## Evidence for editorial review

- DS-Rank M=5 improves Tiny AP by 2.812 and 0.920 percentage points against Dense 992 on official validation and test-dev. It improves both tiny metrics against Dense 992 and Dense 1024 on both splits. Full-resolution Dense 1280 leads on accuracy and reaches 2.795 ms against 3.086 ms graph-forward P90, while both reserve 168 MiB and DS uses 39.0% fewer counted FLOPs. Paired scene intervals describe variation conditional on seed 42. [Controlled evaluations](../results/controlled_eval/) · [Resource screen](../results/equal_compute_screen/resource_and_timing_screen.csv)
- The five saved external checkpoint runs use the same splits and metric definitions, with differences in training horizons, initialization, checkpoint choice, postprocessing and profiles disclosed. P90 for external rows comes from isolated replays. Controlled P90 comes from paired, rotated trials. [External benchmark](../results/external_baselines/external_baselines_summary.json)
- The three official-validation examples show additional tiny matches and selected-tile score or class failures. The images illustrate the per-target diagnosis. The formal checkpoint and operating-point lock uses `train_monitor` and `clean_100`, with zero image or scene overlap against either reporting split. Prior exploratory inspection of both benchmark splits is disclosed. [Qualitative scene records](../results/qualitative/qualitative_scenes.json) · [Split audit](../../shared/data_and_split_audit.json)

## Proof and submission checks

- [x] Incorporate the confirmed affiliation, corresponding email, ORCID, eight keywords, biography, funding and AI disclosure, and code release statement.
- [x] Check all three offline PDFs and logs. The main paper contains 34 scholarly references and one AI tool reference. RFLA is Reference [12] and lists all six authors.
- [ ] Build and review the native IEEE Access PDF with the official template files, then upload that PDF with its matching sources. [IEEE Access submission guidelines](https://ieeeaccess.ieee.org/authors/submission-guidelines/)
- [ ] Approve the final disclosure against the author's own record of AI use. The previous draft also described assistance with the architecture schematic. This revision identifies schematic presentation under typesetting and formatting. Confirm the scope and the affected material before signing off.
- [ ] Confirm portal metadata and related-manuscript disclosure. [Companion disclosure](../../shared/related_manuscript_disclosure.md)
- [ ] Sync the staged primary files when Windows grants write access. [Exact source and destination paths](../revision_summary.md)
