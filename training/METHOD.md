# What was trained

This is a CPU transfer-learning experiment. It starts with the Ultralytics YOLOv8s COCO checkpoint. The backbone, neck, box regression and other classification channels stay frozen. For each of three detection scales, the optimizer updates 128 coefficients and one bias per target label. That makes 2,709 trainable values across seven labels. The saved file is a full Ultralytics checkpoint and requires no custom model class.

## Data

The [manifest](manifest.json) records image ID, split and non-crowd boxes in original COCO x, y, width, height coordinates. The source is COCO train2017, with a seed of 2026. The sampling quotas favor fork and spoon scenes and require at least one target of area 550 pixels or more by bounding box for the sampled category. Other annotated tableware in the image stays in the labels. The seven labels are bottle, wine glass, cup, fork, knife, spoon and bowl. Plates still rely on optional rim estimation. The raw training photos are not bundled. [COCO dataset and terms](https://cocodataset.org/#termsofuse).

The split has 700 training, 150 validation and 150 test photos. Only ten have one cup, one fork and one spoon. Before fitting, stratification allocated five, two and three such images respectively. `training/check_data.py` checks for ID overlap with previous benchmarks and identical image bytes across splits. See [split details](data_summary.json). The 150 test photos were held out from this fine-tuning run. The original YOLO pretraining used COCO train2017, so the starting model may have seen them. Treat the separate COCO val2017 results as a complementary comparison. Neither dataset represents a controlled sample of actual hotel tables.

## Optimization

1. Resize and pad each image to 640 square. Cache the input to the last classification layer at each scale. Keep the 128 strongest tableware proposals per scale using only the original detector scores. This limits training cost and cannot create new box proposals.
2. For each proposal and class, compute the largest overlap with any labeled box of that class. Convert overlap to a target that rises linearly from zero at IoU 0.35 to one at 0.75. Mix 20% of that target with 80% of the pretrained probability. The ground-truth component rewards better labels while the original detector constrains score changes.
3. Train with binary cross entropy plus squared deviation from pretrained weights, batch size 20 and AdamW with learning rate 0.00015. The selected run used ten epochs. The first pilot used 75% overlap targets, a higher learning rate and less weight on negatives. It increased false positives substantially on validation, so it was rejected. Its [log](first_pass_epochs.csv) is separate from the [selected run](epochs.csv).
4. Among trained epochs with at least 80% validation precision at a 60% confidence threshold, select the highest validation mAP50. Epoch 3 won. The validation calculation uses cached square-image candidates and class-wise NMS. The full test uses the saved checkpoint with normal Ultralytics inference. Differences in padding and candidate selection mean these two scores should be read separately.
5. The updated weights replace only the seven class rows per scale. Ultralytics stores its checkpoint in half precision. Compared in half precision, 2,700 values changed and all changes belonged to the selected channels. The saved model leaves the other classes available.

## Reading metrics

The evaluation computes custom AP50 as the area under the precision envelope with one-to-one matching to non-crowd boxes at IoU of at least 0.50. It averages AP over seven categories. Confidence starts at 0.01 for AP. Precision and recall pool the seven labels at 0.60. This custom measure differs from official COCO mAP50–95. Duplicate detections count as false positives. CPU timings include concurrent tasks and should not be used for hardware comparisons.

Decision accuracy uses only the original three required classes. Review counts as incorrect against the binary ground truth. An exact match requires all three counts to be correct, including zeros. Inspect the number of complete scenes before interpreting successes. The external CSV uses a 0.25 detection floor and the same 0.60 count threshold for both models. Historical comparisons for detailed mode use a different resolution and threshold.

## Reproduce

Use a separate copy because the scripts replace the results and trained file. From the project root, install requirements and run `bash train.sh`. Allow network access to the COCO archive, individual images and pretrained weights. The bundled manifest fixes the split. The run used Python 3.12, PyTorch 2.8.0 CPU, torchvision 0.23.0 and Ultralytics 8.4.224. The GPU is optional for feature extraction. The small head optimization uses the CPU. If changing the model, manifest or resize policy, use a fresh cache directory. Never use the previous test images to tune a threshold.
