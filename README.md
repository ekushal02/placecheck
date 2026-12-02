# PlaceCheck
A dining-hall training prototype that checks one setting for a cup, fork and spoon. Upload a JPG or PNG, confirm visibility, and select Analyze. The app presents a decision, item-level instructions, counts, and an annotated image.

## Open the deliverables
- [Measured results](evaluation/RESULTS.md) and [all 40 predictions](evaluation/results.csv)
- [30-second captioned walkthrough](docs/PlaceCheck_Demo.mp4) using screenshots from the running app
- [Approved proposal](docs/PlaceCheck_Proposal.pdf)

## Run on Kushal's Mac
From this extracted project directory:
```bash
conda activate placecheck
python -m pip install -r requirements.txt
PYTHONPATH=. python -m streamlit run frontend/app.py
```
The ZIP includes the model weights and benchmark images. For a new environment, first run conda create -n placecheck python=3.11 -y.

## How it works
backend/detector.py converts YOLOv8n predictions to labeled boxes. backend/rules.py counts cup, fork and spoon detections with confidence at least 0.60. A possible target scoring from 0.25 to below 0.60, an incomplete view or no accepted objects triggers Review. A clear exact checklist gives Ready. A count discrepancy gives Adjust. The Streamlit interface displays the decision and highlights uncertain boxes in orange.

## Reproduce
```bash
python -m unittest discover -s tests -v
PYTHONPATH=. python evaluation/run.py
```
Nine automated tests passed, covering checklist boundaries, combined missing and excess items, invalid upload and the Streamlit upload/visibility/Analyze workflow with actual inference. The user also demonstrated the frontend on macOS. Benchmark timings were measured on a Linux CPU after warm-up, excluding image decoding and UI time. Rerunning replaces the result CSV and summary locally.

## Evaluation and limitations
The final data source changed from the proposed phone photos to a fixed selection of COCO 2017 validation images. The manifest records image IDs and non-crowd annotated counts. Source links and licenses are in evaluation/image_sources.csv. Ten development and thirty distinct held-out images were selected by annotation counts before inference. No fine-tuning or test-based threshold selection was performed. One-photo dining-station performance remains unmeasured.

On the held-out benchmark, 22 decisions were Review and 8 were Adjust. None were Ready. Zero false Ready decisions therefore came with zero recognition of the five annotated complete scenes. A correct Adjust status can still contain a wrong item instruction. The 90% decision goal was missed. Whole-image exact count was 2/30; the proposal's clear-station count target requires an independently labeled clear-station subset. The CPU result met the two-second threshold on the evaluation machine.

## Demonstration
![Correct missing-spoon alert](docs/screenshots/missing-spoon.png)

The controlled demonstration used generated place-setting images. These were kept separate from the COCO benchmark. An additional fork label on a spoon produced an incorrect extra-fork recommendation.

![Extra-fork error](docs/screenshots/extra-fork-error.png)

## Proposal audit and inspection tools
See [proposal audit](docs/Proposal_Audit.md) for fulfilled requirements and remaining evidence. Review now explains which item was uncertain, whether visibility was unconfirmed, or whether the detector found no accepted items. Expand the score table to compare counted and borderline detections. Each analysis also displays the predictor device and single-image inference time.

## Station inspection interface
Choose Upload photo, Browser camera or Try an example. Confirm visibility and press **Check this setting**. The action and counts appear beside the marked image. Under Inspection details, inspect confidence scores, the actual inference device, and elapsed detection time, or save one inspection as CSV. Changing the photo or visibility clears the previous result.

### Jetson USB camera
Run the app in the Jetson environment with its working CUDA-enabled PyTorch and Ultralytics installation. From the project root:
```bash
PLACECHECK_CAMERA_INDEX=0 PYTHONPATH=. python -m streamlit run frontend/app.py --server.address 127.0.0.1
```
Forward the port from the Mac with `ssh -L 8502:127.0.0.1:8501 jetson@JETSON_IP`, open http://localhost:8502 and select Station USB camera. Capture one frame, confirm visibility and run the inspection. This source opens a USB camera on the Jetson. Browser camera uses the camera on the browsing device. Inside Docker, the running container needs the USB video device, GPU access for CUDA inference, and an accessible server port. The device field reports what YOLO used; a CPU result means that run used CPU. Hardware timing and camera capture on a physical Jetson remain unverified.

See [Jetson connection and camera walkthrough](docs/Jetson_Quickstart.md).
