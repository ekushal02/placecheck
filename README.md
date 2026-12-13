# PlaceCheck
**Dining-station inspection and live tableware monitoring on NVIDIA Jetson**  
Kushal Erramilli · University of Maryland, Baltimore County

PlaceCheck helps a trainee check one place setting and lets a supervisor review how items at that table changed during service. The Jetson runs the detector on a USB webcam feed. A browser on the Mac displays the result and the searchable event log.

[Original inspection video](docs/PlaceCheck_Demo.mp4) · [Original proposal](docs/PlaceCheck_Proposal.pdf) · [Baseline evaluation](evaluation/RESULTS.md) · [Jetson setup](docs/Jetson_Quickstart.md)

## Two workspaces

**Single inspection** accepts a JPG, PNG, browser camera, Jetson webcam or included example. Capture or upload one image, confirm visibility and check the result. Ready means the required quantities match. The default is one cup, fork and spoon. Adjust names a discrepancy. Review takes priority for incomplete views, uncertain required items, unavailable required classes or no accepted items. Compare the original and annotated image, inspect confidence scores and save the result as CSV.

**Live table monitor** processes a fixed view in the background while the server runs. Give the table a name, choose which items should have a quantity of one, and press **Start monitoring**. The dashboard shows current counts, uncertain items, the latest change, device and processing time. Stop monitoring before moving the camera or changing table names. One server process handles one camera and one active table at a time. Saved history is separated by table and session.

| Item | Detection method |
|---|---|
| Cup, fork, spoon, knife, bowl, wine glass, bottle | Pretrained YOLOv8n with COCO classes |
| Plate | Experimental OpenCV rim detection for large, round, overhead plates. The default weights lack a plate class. Bowls and other circles can produce false positives. Toggle the estimate off if unsuitable. |

Single inspection scans every supported class. Optional counts appear under **Other tableware**. For two bottles and one fork, select only bottle and fork under **Required items**, then set bottle to 2 under **Expected quantities & plates**. Confirm visibility and click **Check this setting**. Use **Verify or correct labels** to reclassify or ignore a numbered box. Blue labels indicate manual edits. Inspection details preserve the original predictions. Edits apply to this inspection only and do not train the model or change live history.

Both workspaces accept an optional local YOLO detection model with matching English class names through `PLACECHECK_MODEL=/path/to/best.pt`. A native plate class takes priority over the rim estimate. No custom weights were trained for this release.

## Run the Jetson demo

Use the existing course container with its NVIDIA PyTorch environment. The [connection guide](docs/Jetson_Quickstart.md) covers the Mac, SSH and Docker steps. In the container:

```bash
conda activate yolo_gpu
cd /home/jetson_labs/placecheck
bash run_jetson.sh
```

Open http://localhost:8510 on the Mac through the SSH tunnel. The launcher sets camera 0, Eastern time and the Python Protobuf implementation. To change the camera, run `PLACECHECK_CAMERA_INDEX=2 bash run_jetson.sh`. The dashboard reports the actual inference device. Only claim GPU execution when it shows CUDA.

1. Fix the camera above one table with diffuse lighting. Choose **Live table monitor**, enter a table name and start monitoring. Wait for the opening counts.
2. Add a spoon to the visible table. Wait for its count to settle. Slide it well across the frame, pause, remove it, pause, then put a spoon back. Allow at least three clear observations after each change.
3. Ask **Is there a spoon?**, **When was the spoon placed?**, **How many spoons moved in the last 10 minutes?** or **How many plates are visible?** Click **Ask / refresh history**. For a specific interval, choose the date and time controls or ask **How many spoons were removed from 5 am to 7 am?** The end is exclusive. Use 7:01 am to include an event at 7:00 am.
4. If you personally saw someone use an item, select **Record a use you observed** and confirm once. Ask **How many spoons were used?** to see staff confirmations alongside automatic removals and additions.
5. Export the history CSV and stop monitoring. Switching pages or closing a tab can leave the background worker running. Stop it explicitly or shut down the server with Ctrl+C.

## How to interpret events

A first stable count establishes a baseline. Three consecutive matching counts confirm a change. An increase of two logs an addition of two. A decrease logs a removal. At unchanged count, a detected center farther than 12% of the frame diagonal from every prior center for three readings suggests a shift. Event time is the confirmation time. Borderline detections pause updates for that item. Live decisions use stable counts and the selected checklist. Keep the entire table in view.

For example, a spoon added at 5 am, removed at 6 am and added at 7 am produces two additions and one removal if all three transitions were observed. A camera cannot prove how many distinct spoons were used, who handled them or whether the returned spoon was clean. The **confirmed use** count comes from staff. Occlusion, glare, missed detections, camera motion and multiple similarly positioned objects can distort totals. An immediate swap at the same location may be invisible.

The question box is a local, rule-based interface over AI detections and SQLite. It recognizes item names, current counts, movements, use and timestamps. Current counts refer to the active stream. Historical answers use the selected interval. Timeline answers show up to eight recent changes. Use the CSV for full detail. The screen refreshes live counts automatically. Press **Ask / refresh history** to update the historical snapshot. Periods without observations provide no evidence of activity.

## Local setup and verification

Use Python 3.11 on a Mac or Linux laptop. The downloaded ZIP includes the weights and 40 images. On a GitHub clone, run the optional asset command to restore the sample and weights. Run from the repository root.

```bash
python -m pip install -r requirements.txt
python evaluation/prepare_demo.py
python -m unittest discover -s tests -v
PYTHONPATH=. python -m streamlit run frontend/app.py
```

Live USB mode uses Linux V4L2. For the Mac, use upload or browser camera in Single inspection. No API keys are needed. Runtime events are stored locally in `runtime/events.sqlite3`. Keep this folder and camera data out of Git. The app does not archive video. Use the localhost tunnel for access.

## Evaluation and limits

The original evaluation used 40 COCO 2017 validation images, split into 10 development and 30 held-out scenes. This replaced the proposed phone-photo study. The visibility flag was true throughout. Images included shared dining tables and cropped food scenes.

| Original three-class inspection metric | Held-out result |
|---|---:|
| Correct decisions | 6/30 (20%) |
| Exact counts of all three items | 2/30 (6.7%) |
| Deficient scenes marked Ready | 0/25 |
| Median warm inference on evaluation CPU | 37 ms |

The app returned Review 22 times, Adjust eight times and Ready zero times. It missed the decision accuracy goal. These results apply to the initial single-image workflow. Live monitoring, plate estimates and single-station accuracy require separate physical evaluation. The original Jetson camera workflow was demonstrated by the author. The expanded monitor was tested with simulated camera input and real YOLO inference on a Linux CPU. The timing above is from the original benchmark.

[Per-image results](evaluation/results.csv) · [Image credits and licenses](evaluation/image_sources.csv) · [Evaluation manifest](evaluation/manifest.csv)

Run `PYTHONPATH=. python evaluation/run.py` to reproduce the original benchmark. It can download missing COCO images and replaces the local summary and results. The test suite covers the original UI, camera failures, decision rules, time filters, movement, false changes from brief dropouts, item questions and synthetic plate geometry.

## Project layout

- `backend/` contains the single-photo rules, live detection, tracking, camera worker and event store.
- `frontend/` contains the Streamlit inspection desk and table dashboard.
- `evaluation/` contains the benchmark, labels and asset preparation script.
- `tests/` contains automated checks. The original demo and proposal are in `docs/`.

## Example inspection

![Missing spoon in a generated practice setting](docs/screenshots/missing-spoon.png)
