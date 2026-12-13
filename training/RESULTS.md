# PlaceCheck model results

The fine-tuned checkpoint changes YOLOv8s classification scores for seven tableware labels. It preserves the standard 640-pixel input and 60% counting threshold. No manual edits entered these results.

## Test split held out from this fine-tuning run

All three models saw the same 150 images from COCO train2017. The base models may have seen them during their original pretraining. Only 3 images met the complete checklist. The other 147 required Adjust. This is an exploratory comparison, not a real-world accuracy estimate.

| Model | mAP50 | Precision | Recall | Decisions | Exact counts | Review | False Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| placecheck_s.pt | 63.3% | 83.6% | 48.9% | 35/150 | 82/150 | 113 | 0/147 |
| yolov8s.pt | 63.5% | 90.8% | 41.9% | 32/150 | 84/150 | 117 | 0/147 |
| yolov8n.pt | 48.6% | 93.2% | 27.2% | 22/150 | 61/150 | 128 | 0/147 |

Fine-tuning improved recall and reduced total absolute count error from 142 to 131 compared with the starting YOLOv8s. It produced three additional correct decisions, but precision fell and exact counts fell from 84 to 82. Only one of the three complete scenes received Ready. Seven-class AP50 and checklist decision accuracy measure different things. A correct count can still yield Review when other low-confidence candidates appear.

## Separate comparisons on COCO val2017

These images do not overlap the fine-tuning dataset. Earlier experiments already examined them. Neither scene group represents a controlled Jetson trial. The original test includes five complete settings, while every additional scene expects Adjust.

| Set | Model | Correct decisions | Exact counts | Review | False Ready |
|---|---|---:|---:|---:|---:|
| test | yolov8n.pt | 6/30 | 2/30 | 22 | 0 |
| test | yolov8s.pt | 9/30 | 7/30 | 19 | 0 |
| test | placecheck_s.pt | 8/30 | 9/30 | 20 | 0 |
| additional | yolov8n.pt | 37/229 | 23/229 | 191 | 1 |
| additional | yolov8s.pt | 62/229 | 46/229 | 165 | 2 |
| additional | placecheck_s.pt | 70/229 | 57/229 | 157 | 2 |

The nano reference comes from the archived [original comparison](../evaluation/comparison.csv) and [additional comparison](../evaluation/additional.csv). The other two rows per set use the same resolution and counting threshold. See [individual predictions](external.csv).

## Deployment recommendation

Keep the original default for speed. Use the fine-tuned option for comparison and verify any unexpected box. A test on the annotated two-bottle screenshot still labeled the left bottle as a cup. Better training data should include overhead water bottles, mugs, clear glass, difficult reflections and more correctly set tables from the actual deployment camera.

[Method and reproduction](METHOD.md) · [Validation log](epochs.csv) · [Per-class metrics](metrics.csv) · [Per-image results](per_image.csv)
