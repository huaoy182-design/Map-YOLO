# Revision summary — Map-YOLO-PX for IEEE JSTARS

**Paper 2 is 100% experiment-complete.** The verified submission package is in **final_integration/** within PX. It contains the final manuscript, supplement, cover letter, and their build logs and PDFs. Submission awaits author confirmation of the remaining **[AUTHOR_TO_CONFIRM: ...]** metadata. The original manuscript and readiness file could not be updated in place because Windows denied writes and replacement.

## Final YOLO26s validation

- The second detector has 9.47M parameters and 20.8 GFLOPs. It was adapted on VisDrone at 640 pixels for 15 epochs. The training-validation peak was 0.17214 mAP50–95 at epoch 14. The recorded SHA-256 identifies epoch-15 **last.pt** as the checkpoint evaluated on the 548 official_val images. The CSV and JSON exports agree in every field.
- The full seven-method table includes All AP, All AP50, Tiny AP, Tiny AP50, tiny recall, tiny false positives per image, recovered tiny matches, and lost original tiny matches. Within CTCF, All AP increases from 16.06% through 16.12% and 16.22% to 16.50%. The combined variant gains 0.44 pp All AP and 0.28 pp Tiny AP based on displayed values (0.2867 pp Tiny AP from the raw export). The interaction is positive for both metrics.
- Unrefined Confirm preserves all 3,429 Scout tiny matches. The two refined variants each lose seven. NMS loses 81 and WBF loses 603. NMS obtains 17.69% All AP, 9.24% Tiny AP, and 15.79 tiny FP per image. WBF obtains 17.86% All AP, 9.09% Tiny AP, and 4.96 tiny FP per image.
- Both plain fusers beat all tested CTCF configurations on All and Tiny AP. YOLO26s emits end-to-end detections with different scoring and duplicate handling from the YOLOv11n Scout. The paper documents limited calibration transfer and treats these detector differences as a plausible explanation. Their individual effects were not isolated.

## Final checks

| Check | Verified result |
| --- | --- |
| Experiment placeholders in final main and supplement | 0 |
| Main abstract | 220 words in one paragraph |
| Offline Tectonic build, main / supplement / cover letter | Passed, 9 / 3 / 2 pages |
| Errors, undefined references/citations, and overfull hboxes | 0 in each final log |
| YOLO26s table audit | All seven method names and 56 numeric cells agree with both exports at the displayed precision |

The native DOTA comparison and the exact C-4/C-8 replay are integrated. Host RSS and historical SCAHI raw provenance remain documented limitations of the saved evidence. The author metadata covers contact and affiliation details, funding and conflicts, AI disclosure, submission date, APC arrangements, prior dissemination, and author approval.

[Final manuscript source](final_integration/paper/main.tex) · [Final readiness review](final_integration/readiness.md) · [Run manifest](run_manifest.csv) · [YOLO26s results](results/second_detector_yolo26s/)
