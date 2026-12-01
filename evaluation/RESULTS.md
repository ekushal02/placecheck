# PlaceCheck results

Whole-image benchmark on selected COCO 2017 validation scenes. Counts use non-crowd annotations. The complete-view input was held true to evaluate model-driven decisions. Group dining, cropped images and clutter are included. This measures agreement with an image-wide checklist; it does not establish single-station accuracy.

| Split | Decisions correct | Exact counts | Deficient marked Ready | Median warm inference |
|---|---:|---:|---:|---:|
| dev | 1/10 | 0/10 | 0/8 | 0.040 s |
| test | 6/30 | 2/30 | 0/25 | 0.037 s |
