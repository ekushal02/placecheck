# PlaceCheck
A dining-hall training prototype that checks a photo for one cup, one fork and one spoon. The first submission and project manual are in docs/.

## Run locally
From the extracted placecheck directory on macOS or Linux, use Python 3.11:
```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
PYTHONPATH=. python -m streamlit run frontend/app.py
```
Open the local address printed by Streamlit. The first analysis downloads yolov8n.pt. For an offline demo, download the weights during setup and leave the file in the project root. Upload a phone photo and confirm visibility before analyzing. Clear the visibility checkbox for cropped or obscured settings.

## Publish the existing commit history
From this project directory with GitHub CLI installed and signed in:
```bash
gh repo create placecheck --private --source=. --remote=origin --push
```
For the rest of the checkpoints, data collection protocol and final video sequence, open docs/PlaceCheck_Master_Manual.md.

## Current evidence
Decision logic tested using sample detection records. Real-photo checks, performance measurements and the final recording are pending. A missed detection can make an item look absent. Inspect the photo before changing the setting.

## Demo results

PlaceCheck checks a setting for one cup, one fork and one spoon.
These examples use generated images during development.

### Missing spoon
PlaceCheck detected one cup, one fork and zero spoons. It returned
**Adjust** and instructed the user to check for one missing spoon.

![PlaceCheck correctly flags a missing spoon](docs/screenshots/missing-spoon.png)

### Known limitation
In this complete setting, the detector also labeled the spoon as a
fork. PlaceCheck counted two forks and incorrectly recommended
removing one. Evaluation on held-out phone photos is pending.

![PlaceCheck counts an extra fork in a complete setting](docs/screenshots/extra-fork-error.png)
