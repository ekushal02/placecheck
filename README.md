# PlaceCheck

**Dining-table inspection and live monitoring on NVIDIA Jetson**

Kushal Erramilli · University of Maryland, Baltimore County

PlaceCheck compares a photo of a dining station with a checklist and tells staff what to check before seating a guest. A second mode watches one table and records when items appear, disappear or move.

[Watch the original demo](docs/PlaceCheck_Demo.mp4) · [Run locally](#run-locally) · [Jetson setup](#run-the-jetson-demo) · [Model results](#model-results) · [Proposal](docs/PlaceCheck_Proposal.pdf)

## A six-object camera test

![Jetson USB camera inspection showing a plate, bowl, bottle, fork and two spoons beside the checklist](docs/screenshots/station-test.jpg)

The table held a plate, a bowl, a bottle, a fork and two spoons. The checklist also required a cup. The app correctly flagged the absent cup, but it missed several objects that were on the table.

| What the camera saw | What PlaceCheck did |
|---|---|
| Fork at 92% confidence | Counted one fork and flagged additional uncertain candidates. |
| Bowl at 52% confidence | Asked for verification because the score fell below 60%. |
| Two spoons with conflicting labels | Counted neither spoon and flagged the predictions for review. |
| Plate and bottle | Reported shortages even though both were visible. |

This run used the default YOLOv8n detector at 640 pixels on the Jetson GPU (`cuda:0`). It illustrates why an operator should verify the photo before acting on a shortage.

## How the checklist works

By default, the checklist expects one cup, one fork and one spoon. The detector recognizes those items plus bottles, bowls, wine glasses and knives. OpenCV can estimate plates from round rims, which can also pick up bowls and other circular objects.

| Decision | When it appears | Operator action |
|---|---|---|
| **Ready** | All required quantities match and no review condition applies. | Confirm the setting. |
| **Adjust** | A required count is too high or too low and the view passes the review checks. | Check the named item. |
| **Review** | The view is incomplete, no required item was confirmed, or a required class is unavailable or uncertain. | Verify labels or retake the photo. Review takes priority. |

Green boxes count toward the checklist at 60% confidence or above. Orange boxes mark candidates from 25% to below 60%. **Verify or correct labels** lets staff relabel or ignore a box. Blue marks a manual edit. **Inspection details** keeps the original predictions for comparison.

### Three examples from the original interface

| Missing spoon | Uncertain cup | Incorrect fork label |
|---|---|---|
| [![Cup and fork with a missing spoon](docs/screenshots/missing-spoon.png)](docs/screenshots/missing-spoon.png) | [![Visible cup below the counting threshold](docs/screenshots/uncertain-cup.png)](docs/screenshots/uncertain-cup.png) | [![A spoon mistaken for an extra fork](docs/screenshots/extra-fork-error.png)](docs/screenshots/extra-fork-error.png) |
| The checklist catches a missing item in a generated practice photo. | A visible cup can still need review. | A wrong label can produce an incorrect recommendation. |

## Live table history

![The Table 1 dashboard with date filters, a question field and time-stamped events](docs/screenshots/table-history.jpg)

In this earlier Table 1 session, a bottle shifted at **9:56:52 pm** and the count stayed at two. Ten seconds later the monitor logged a removal and the count fell to one. The event log distinguishes movement from a change in quantity. Only staff can confirm actual use.

The question box uses local rules to search SQLite. Try *How many bottles moved in the last 10 minutes?* or *Show fork history*. Export the CSV to check individual timestamps. [How events are recorded](#how-to-interpret-events)

## Model results

The study used 1,000 COCO train2017 photos. I used 700 for training, 150 for validation and 150 for testing. The test images stayed out of fine-tuning, though the pretrained detectors may have seen them before. Only **3 of the 150** test photos contained exactly one cup, one fork and one spoon.

### Which checkpoint did I select?

I froze the layers that locate objects and updated 2,709 classifier values across seven labels and three detection scales. Epoch 3 had the highest validation mAP50 among the ten training epochs and met the 80% precision requirement. Training loss continued to fall after that point.

![Training loss and validation mAP50 over ten epochs. Validation peaked at 64.65% in epoch three.](docs/plots/training-progress.svg)

[Epoch log](training/epochs.csv) · [Training method](training/METHOD.md) · [Split counts](training/data_summary.json)

### How did the detectors compare?

At the same 60% confidence threshold, fine-tuning YOLOv8s improved recall from **41.9% to 48.9%** and lowered precision from **90.8% to 83.6%**. The model found more labeled objects and produced more false positives. The plots label this checkpoint “Fine-tuned S”.

![Precision and recall for YOLOv8n, YOLOv8s and fine-tuned YOLOv8s](docs/plots/detector-comparison.svg)

### Which items were hardest?

Spoons and forks scored lowest. AP50 summarizes precision and recall across confidence thresholds, requiring at least 50% overlap between predicted and annotated boxes. The tuned model averaged **63.3% mAP50** across seven classes. Plate estimates use a separate geometric method.

![Tuned model AP50 ranged from 50.8% for spoons to 82.2% for bowls](docs/plots/per-item-ap50.svg)

### Did the checklist improve?

On the three-item checklist, the tuned detector produced **35 correct decisions out of 150**, up from 32 for pretrained YOLOv8s. Exact matches for all three quantities fell from 84 to 82. The benchmark expected Ready or Adjust, so it scored Review as a missed decision.

![Correct decisions and exact counts for all three detectors on the same 150 photos](docs/plots/checklist-results.svg)

### Why did the app ask for review so often?

An uncertain extra candidate can trigger review even when the confirmed counts are correct. Of the 82 photos with exact counts, 61 still went to review. The tuned model approved only one of the three complete settings.

![Of 150 photos, 113 received Review, 36 received Adjust and one received Ready](docs/plots/review-outcomes.svg)

[Model metrics](training/metrics.csv) · [Per-image predictions](training/per_image.csv) · [All benchmarks](training/RESULTS.md)

## Detector options

In **Single inspection**, leave **Detailed photo scan** off to select a detector. In **Live table monitor**, choose the detector before starting the session and stop monitoring before switching.

| Option | Image size | Count threshold | Use |
|---|---:|---:|---|
| Default YOLOv8n | 640 px | 60% | Original baseline and the Jetson screenshot above |
| Pretrained YOLOv8s | 640 px | 60% | Larger reference model |
| PlaceCheck fine-tuned | 640 px | 60% | Compare the updated classifier with pretrained YOLOv8s |
| Detailed photo scan | 960 px | 50% | Second inspection with pretrained YOLOv8s, photos only |

Set `PLACECHECK_MODEL=/path/to/best.pt` for trusted custom weights with compatible class names. A model with a plate class takes priority over rim estimation. Detailed scan overrides custom weights for that photo.

On the original 30 test images the optional profile improved exact counts from 2 to 9 and correct decisions from 6 to 9. On 229 additional deficient scenes, exact counts rose from 23 to 49, but false Ready calls rose from 1 to 2. Treat the detailed result as a second opinion. See [comparison and limitations](evaluation/MODEL_COMPARISON.md).

## Run locally

Use Python 3.11 and run the following from a Mac or Linux terminal. Start in a new directory. If you already have the repository, start in its root and skip the first two commands. The first setup needs internet access.

```bash
git clone https://github.com/ekushal02/placecheck.git
cd placecheck
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluation/prepare_demo.py
python training/restore.py
python -m unittest discover -s tests -v
PYTHONPATH=. python -m streamlit run frontend/app.py
```

`training/restore.py` verifies the pretrained YOLOv8s checksum and restores 2,709 classifier values. It preserves an existing `placecheck_s.pt`. All 355 state tensors matched the original checkpoint in a CPU verification run. File checksums can differ because Ultralytics saves new metadata. To repeat the training experiment, see [Method](training/METHOD.md).

On a Mac, use upload or browser camera for single inspection. Live USB capture uses Linux V4L2. The Jetson launcher sets the camera index. The application stores event data in `runtime/events.sqlite3` locally and does not archive live video. No API keys are required.

## Run the Jetson demo

Connect the USB camera and stop any previous PlaceCheck server. After the local setup above, run this command on the Mac from the project root. Replace `YOUR_JETSON_IP` with the current address.

```bash
bash deploy_mac.sh YOUR_JETSON_IP
```

The helper copies the prepared project to `placecheck_trained`, opens an SSH tunnel and starts Streamlit in the course container. Keep the terminal open. The container needs the USB device mounts and the `yolo_gpu` environment. See the [manual deployment guide](docs/Jetson_Quickstart.md) for the alternative setup in `placecheck`.

Open http://localhost:8510 on the Mac through the SSH tunnel. The launcher sets camera 0, Eastern time and the Python Protobuf implementation. To change the camera, run `PLACECHECK_CAMERA_INDEX=2 bash run_jetson.sh`. The dashboard reports the actual inference device. A device such as `cuda:0` indicates GPU inference.

1. Fix the camera above one table with diffuse lighting. Choose **Live table monitor**, enter a table name and start monitoring. Wait for the opening counts.
2. Add a spoon to the visible table. Wait for its count to settle. Slide it well across the frame, pause, remove it, pause, then put a spoon back. Allow at least three clear observations after each change.
3. Ask **Is there a spoon?**, **Show spoon history**, **How many spoons moved in the last 10 minutes?** or **How many plates are visible?** Click **Ask / refresh history**. For a specific interval, choose the date and time controls or ask **How many spoons were removed from 5 am to 7 am?** The end is exclusive. Use 7:01 am to include an event at 7:00 am.
4. If you personally saw someone use an item, select **Record a use you observed** and confirm once. Ask **How many spoons were used?** to see staff confirmations alongside automatic removals and additions.
5. Export the history CSV and stop monitoring. Switching pages or closing a tab can leave the background worker running. Stop it explicitly or shut down the server with Ctrl+C.

## How to interpret events

A first stable count establishes a baseline. Three consecutive matching counts confirm a change. An increase of two logs an addition of two. A decrease logs a removal. At unchanged count, a detected center farther than 12% of the frame diagonal from every prior center for three readings suggests a shift. Each timestamp comes from the frame that confirms the change. Borderline detections pause updates for that item. Live decisions use stable counts and the selected checklist. Keep the entire table in view.

For example, a spoon added at 5 am, removed at 6 am and added at 7 am produces two additions and one removal if all three transitions were observed. A camera cannot prove how many distinct spoons were used, who handled them or whether the returned spoon was clean. The **confirmed use** count comes from staff. Occlusion, glare, missed detections, camera motion and multiple similarly positioned objects can distort totals. An immediate swap at the same location may be invisible.

The question box is a local, rule-based interface over AI detections and SQLite. It recognizes item names, current counts, movements, use and timestamps. Current counts refer to the active stream. Historical answers use the selected interval. Timeline answers show up to eight recent changes. Use the CSV for full detail. The screen refreshes live counts automatically. Press **Ask / refresh history** to update the historical snapshot. Periods without observations provide no evidence of activity.

## Original benchmark and limitations

The [proposal comparison](docs/Proposal_Audit.md) records the original targets and outstanding field tests. The original evaluation used 40 COCO 2017 validation images, split into 10 development and 30 held-out scenes. This replaced the proposed phone-photo study. The visibility flag was true throughout. Images included shared dining tables and cropped food scenes.

| Original three-class inspection metric | Held-out result |
|---|---:|
| Correct decisions | 6/30 (20%) |
| Exact counts of all three items | 2/30 (6.7%) |
| Deficient scenes marked Ready | 0/25 |
| Median warm inference on evaluation CPU | 37 ms |

The app returned Review 22 times, Adjust eight times and Ready zero times. It missed the 27/30 decision target and failed to mark any of the five complete scenes Ready. The absence of false Ready decisions therefore provides little evidence of reliability. These results apply to the initial single-image workflow. Live monitoring, plate estimates and single-station accuracy require separate physical evaluation. The original Jetson camera workflow was demonstrated by the author. The expanded monitor was tested with simulated camera input and real YOLO inference on a Linux CPU. The timing above is from the original benchmark.

[Per-image results](evaluation/results.csv) · [Image credits and licenses](evaluation/image_sources.csv) · [Evaluation manifest](evaluation/manifest.csv)

Run `PYTHONPATH=. python evaluation/run.py` to reproduce the original benchmark. It can download missing COCO images and replaces the local summary and results. The test suite covers configurable photo counts, manual label corrections, the original UI, camera failures, decision rules, time filters, movement, false changes from brief dropouts, item questions and synthetic plate geometry.

## Project layout

- `backend/` contains the single-photo rules, live detection, tracking, camera worker and event store.
- `frontend/` contains the Streamlit inspection desk and table dashboard.
- `evaluation/` contains the benchmark, labels and asset preparation script.
- `training/` contains the fine-tuning code, saved classifier values, split manifest and experiment results.
- `tests/` contains automated checks. The original demo and proposal are in `docs/`.
