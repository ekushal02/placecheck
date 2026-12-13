# Does a larger detector improve PlaceCheck?

The optional **Detailed photo scan** runs pretrained YOLOv8s at 960 pixels and counts scores of 50% or higher. The standard profile runs YOLOv8n at 640 pixels and uses 60%. Both mark scores from 25% up to the count threshold as uncertain. Live monitoring retains its existing model and thresholds.

## Development and evaluation

I compared five pretrained detectors at two input sizes and three thresholds on the ten development images. The [development grid](development_grid.csv) records all 30 combinations. I prioritized exact counts, then correct decisions, then lower count error and a higher threshold in ties. YOLOv8s at 960 and 50% matched all counts in 3 of 10 scenes and the decision in 4. No images from either evaluation set went into training. No weights were fine-tuned for this earlier comparison. See the separate training report for the later experiment. These results measure a combined change in model, input size and threshold. They cannot isolate the contribution of any one change.

The original test results were already known before this experiment. The separate comparison uses the remaining COCO 2017 validation scenes with a non-crowd fork or spoon annotation, excluding all 40 original IDs. Both profiles see identical images and use the original three-class checklist, visibility confirmed, plate estimation off and no human corrections. Exact means all three counts match. The expected decision is Ready only for counts of 1/1/1. Every Review counts as a missed decision. CPU timings exclude model loading and reflect this run only.

## Original 30 test images

| Measure | Standard | Detailed |
|---|---:|---:|
| Correct decisions | 6/30 | 9/30 |
| All counts correct | 2/30 | 9/30 |
| Total absolute count error across three classes | 72 | 42 |
| Review responses | 22 | 21 |
| Correct Ready calls on complete scenes | 0/5 | 1/5 |
| False Ready calls on deficient scenes | 0/25 | 0/25 |
| Median CPU inference in this comparison | 40 ms | 148 ms |

The detailed profile still missed four complete settings. In a separate spot check on a crop of an annotated Jetson screenshot, it misidentified a water bottle as a cup at 81% confidence. This is a qualitative example, not a new test photo. Verify labels before acting.

## Additional scenes

All 229 additional scenes were readable. All 229 expected Adjust under the image-wide checklist. This sample can measure false Ready decisions and count errors, but cannot establish recognition of complete settings. Always predicting Adjust would score 100% here and would make a useless checker.

| Measure | Standard | Detailed |
|---|---:|---:|
| Correct decisions | 37/229 | 74/229 |
| All counts correct | 23/229 | 49/229 |
| Total absolute count error | 573 | 414 |
| Review responses | 191 | 153 |
| False Ready calls | 1 | 2 |
| Median CPU inference | 34 ms | 151 ms |

Use this as a second opinion. The extra false Ready result and slower inference are reasons to retain the standard default. This is an image-wide evaluation. It does not establish performance on the Jetson, live tracking or a single dining station.

## Reproduction

From the project root with dependencies installed, run these separately. The first comparison restores missing original pictures and uses the supplied weights. The second downloads COCO annotations and additional pictures, requiring about 300 MB. The optional development sweep downloads extra models if absent. The scripts replace their own output CSVs, so use a separate copy for reruns.

```bash
PYTHONPATH=. python evaluation/compare.py
PYTHONPATH=. python evaluation/additional.py
PYTHONPATH=. python evaluation/development.py
```

[Original comparison](comparison.csv) and [additional comparison](additional.csv) contain per-image results. [Additional IDs](additional_manifest.csv) come from the [COCO dataset](https://cocodataset.org/). The ZIP omits the additional images and annotations.

## Next training experiment

Use separate, labeled photos from the actual fixed camera. Include complete tables, missing and extra utensils, clear bottles beside cups, glare, shadows and empty surfaces. Label every instance of each class you intend to train. Keep all adjacent frames and near-duplicates from one setup in the same split. Reserve new physical arrangements for testing before selecting thresholds. Compare both pretrained profiles and the fine-tuned model on those same unseen arrangements, including false Ready calls and missed complete settings. Never use the evaluation images for training.
