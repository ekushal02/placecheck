# PlaceCheck
**Dining-station inspection and live tableware monitoring on NVIDIA Jetson**  
Kushal Erramilli · University of Maryland, Baltimore County

PlaceCheck helps a trainee check one place setting and lets a supervisor review how items at that table changed during service. The Jetson runs the detector on a USB webcam feed. A browser on the Mac displays the result and the searchable event log.

[Original inspection video](docs/PlaceCheck_Demo.mp4) · [Original proposal](docs/PlaceCheck_Proposal.pdf) · [Baseline evaluation](evaluation/RESULTS.md) · [Jetson setup](docs/Jetson_Quickstart.md)

## Inspection in action

The original practice image shows one cup and one fork. The checklist expects a spoon as well, so the app asks the operator to check for one missing spoon.

[![PlaceCheck marks a missing spoon as Adjust and shows the detected cup and fork](docs/screenshots/missing-spoon.png)](docs/PlaceCheck_Demo.mp4)

[Watch the original inspection demo](docs/PlaceCheck_Demo.mp4) · [See an incorrect fork prediction](docs/screenshots/extra-fork-error.png) · [See a low-confidence cup](docs/screenshots/uncertain-cup.png)

## What changed after fine-tuning?

All three detectors processed the same 150 COCO train2017 photos. We held these out of fine-tuning, although the base models may have seen them during pretraining. “Fine-tuned S” is the PlaceCheck version of YOLOv8s.

![Precision and recall for three detectors. YOLOv8s recall rose from 41.9% to 48.9% after tuning, while precision fell from 90.8% to 83.6%.](docs/plots/detector-comparison.svg)

The checklist uses only cups, forks and spoons. It can ask for review when a low-confidence candidate appears alongside the correct counts. In 61 of the 82 photos with exact counts, the tuned model still returned **Review**.

![On 150 test photos, the nano, small and fine-tuned models produced 61, 84 and 82 exact counts and 22, 32 and 35 correct decisions respectively.](docs/plots/checklist-results.svg)

Only three photos met the full checklist. These results describe a photo benchmark. Live tracking needs its own timed test.

[Model metrics](training/metrics.csv) · [Per-image predictions](training/per_image.csv) · [Study design](training/METHOD.md) · [All benchmarks](training/RESULTS.md)

## Try the fine-tuned checkpoint

For a fresh clone, follow [Run locally](#run-locally) first. Git excludes model binaries and the example photo. The setup commands download the example and pretrained models, then rebuild the fine-tuned detector from the saved classification weights. The detector menu includes the original YOLOv8n, pretrained YOLOv8s and **PlaceCheck · fine-tuned**. In Single inspection leave **Detailed photo scan** off to use this menu. For live operation, choose the detector before starting the monitor. Stop the monitor to switch models.

**Jetson from a Mac.** Connect the USB webcam and stop the earlier server. From the prepared project root, run the command below using your current Jetson IP. The helper copies the app to a separate placecheck_trained directory, opens an SSH tunnel, starts the course container and runs Streamlit inside yolo_gpu. Keep the terminal open and visit http://localhost:8510. This assumes the course environment, Docker mounts and dependencies already work. Replace the example IP with your current Jetson address. In **Inspection details**, check for `placecheck_s.pt` and the actual inference device before describing a GPU run.

```bash
bash deploy_mac.sh 10.200.149.222
```

**Model study.** I fine-tuned seven YOLOv8s classification outputs across three detection scales using 700 training images. I selected the checkpoint on 150 validation images and evaluated it on 150 held-out images. Recall improved from 41.9% to 48.9% relative to pretrained YOLOv8s, while precision fell from 90.8% to 83.6%. These photos come from COCO train2017 and may overlap the original model pretraining. The app keeps the baseline as its default. [Read all three benchmarks](training/RESULTS.md) and [see the training procedure](training/METHOD.md).

**Rehearsal.** Upload the same photo under each detector. Check the counts, labels and decision before making manual corrections.  Runtime logs stay local. A clean rerun of the study requires the public COCO downloads described in the method.

## Optional detailed photo scan

Turn on **Detailed photo scan** in Single inspection, then check the photo again. The standard mode retains YOLOv8n at 640 pixels and a 60% count threshold. Detailed uses YOLOv8s at 960 pixels and 50%. Both use pretrained weights. Live mode is unchanged.

On the original 30 test images the optional profile improved exact counts from 2 to 9 and correct decisions from 6 to 9. On 229 additional deficient scenes, exact counts rose from 23 to 49, but false Ready calls rose from 1 to 2. Treat the detailed result as a second opinion. See [comparison and limitations](evaluation/MODEL_COMPARISON.md).

## What the operator sees

| Workspace | What to do | What you get |
|---|---|---|
| **Single inspection** | Upload a JPG or PNG, use a browser or Jetson camera, or try the example. Select required items and quantities. | A decision, an annotated photo, confidence scores and a downloadable inspection CSV. |
| **Live table monitor** | Aim a fixed USB webcam at one table. Name the table and select the items that should appear once each. | Stable counts, a time-stamped history of changes, questions about the table and a CSV export. |

### Single inspection decisions

The default checklist expects one cup, one fork and one spoon. By default both workspaces use pretrained YOLOv8n to find cups, forks, spoons, knives, bowls, wine glasses and bottles. An optional OpenCV routine estimates plates from round rims. It can mistake bowls and other circles for plates. A compatible local model with a plate class takes priority over rim estimates. Set `PLACECHECK_MODEL=/path/to/best.pt` to use your own trusted weights with matching class names. For single inspections, Detailed photo scan overrides custom weights until you turn the toggle off. The optional PlaceCheck checkpoint fine-tunes the final class outputs of YOLOv8s.

| Decision | Meaning | Next step |
|---|---|---|
| **Review** | The view is incomplete, a required class is unavailable or uncertain, or the app counted no items. | Check the labels or retake the photo. This decision takes priority. |
| **Adjust** | A required count is too high or too low. | Check the named item before changing the setting. |
| **Ready** | All required quantities match and no review condition applies. | Confirm the visible setting. |

By default the app counts model scores of 60% or higher. It marks scores from 25% to below 60% in orange and ignores lower scores. Rim estimates use geometry and have no model confidence score.

**Example with two bottles.** Select only bottle and fork under **Required items**. Set bottle to 2 under **Expected quantities & plates**. Confirm visibility and select **Check this setting**. Other tableware still appears separately. Use **Verify or correct labels** to reclassify or ignore a numbered box. Blue marks manual edits. **Inspection details** preserves the original predictions. Corrections apply only to this inspection.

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

After preparing the assets above, run `bash deploy_mac.sh YOUR_JETSON_IP` from the Mac. This starts the server in `placecheck_trained`. The following steps are for the alternative manual deployment only. Use the existing course container with its NVIDIA PyTorch environment. The [connection guide](docs/Jetson_Quickstart.md) covers the Mac, SSH and Docker steps. In the container:

```bash
conda activate yolo_gpu
cd /home/jetson_labs/placecheck
bash run_jetson.sh
```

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

## Evaluation and limits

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
