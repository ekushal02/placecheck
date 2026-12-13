# Approved proposal and delivery
| Commitment | Evidence and status |
|---|---|
| One station, three classes, pretrained COCO YOLOv8n | The original baseline used pretrained weights. The optional PlaceCheck model now fine-tunes seven class outputs. |
| Rule thresholds, three outcomes and uncertainty priority | Implemented and covered by rule tests. Review now gives its reason. |
| Upload, visibility control, decision, counts, labeled boxes and retry | Implemented. Expand the score table to inspect disputed detections. |
| 40 staged phone photos, varying lighting and arrangement, separate 10/30 split | Substituted 40 distinct COCO images at the user's request. The manifest records fixed annotated counts. The single-station field study remains outstanding. |
| Exact counts on at least 85% of clear photos | Clear-station target unverified. Whole-image test result was 2/30. |
| At least 27/30 correct decisions | 6/30 on the substitute test set. |
| Zero deficient settings marked Ready | 0/25 on the substitute test set. None of the five complete scenes was marked Ready either. |
| Median warm inference under 2 s on demo laptop | 0.037 s on the evaluation CPU. Laptop median is unverified. Run the benchmark on the laptop to measure it. |
| Demonstrate complete, missing, extra and uncertain settings | Captioned demonstration shows a missing spoon, a low-confidence cup and a false extra fork in a complete setting. Rule tests cover correct Ready and genuine excess. Both still need a successful end-to-end demonstration in the video. |

## Demonstrate the improvements
Upload the white-cup example. After Analyze, compare the review explanation with the orange box and expand the scores. A possible cup below 60% can trigger review while its counted quantity is zero. The device and timing line reports the actual predictor device and elapsed detection call for that image. Model loading is excluded. A first call may include warm-up.

To measure median warm laptop inference without replacing the archived benchmark, extract a separate copy of the package on the laptop and run PYTHONPATH=. python evaluation/run.py in that copy. For an exact replication of the proposal's field study, independently label 10 development and 30 separately staged phone photos before running the detector, record visibility and measure exact counts on clear images. Jetson deployment was outside the approved proposal.
