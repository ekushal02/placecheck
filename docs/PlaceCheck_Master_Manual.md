# PlaceCheck master instruction manual
Owner: Kushal Erramilli | Computer Vision + AI, Proposal 2

## Project agreement
Build a single-photo checker for one dining-hall training station. The checklist is exactly one cup, one fork and one spoon. Photograph a known clear tabletop from above. Only these three classes count. The operator confirms that the entire setting is visible and then checks the model's recommendation before acting. Use Python, a pretrained COCO YOLOv8n detector, Pillow and Streamlit. Run locally on the Mac first. Jetson inference is a stretch demonstration after the laptop version passes. The first submission is the one-page PDF.

## Repository map
| Path | Responsibility |
|---|---|
| docs/ | Proposal PDF and this manual |
| backend/rules.py | Convert scored detections into a status and item-level instructions |
| backend/detector.py | Load the model and normalize detections into (class, confidence, box) records |
| frontend/app.py | Upload, visibility check, analyze button, annotated photo, counts and action |
| tests/test_rules.py | Exercise exact, missing, extra and uncertain cases without model weights |
| evaluation/labels.csv | One row per photo with split, counts, visibility and expected action |
| data/dev and data/test | Private local photos, excluded from Git |
| README.md and requirements.txt | Setup, run, test and reproduce the demo |

## One-week implementation sequence
1. **Proposal and first commit.** Submit the PDF to the course assignment. Assess success against sections 1-7. Keep this manual with the code. Commit the proposal and scope agreement.
2. **Repository and environment.** Extract the starter archive locally. It includes Git history on main. Open the placecheck folder in VS Code. Follow the README setup commands. For a new private GitHub repository, sign in using gh auth login, then run the command below from the project root. If using the website, create an empty private repository named placecheck and copy its HTTPS remote URL. Run git remote add origin followed by that URL, then git push -u origin main. If a collaborator is required, invite the instructor using their confirmed GitHub account.
3. **Collect and label data.** Stage 10 development and 30 held-out photos. For the test set, aim for 8 complete, 8 missing, 7 extra or mixed and 7 visibly cropped or obscured. Separate capture sessions, backgrounds and arrangements between splits. Include both metal and plastic utensils. Record actual counts before obscuring objects. Mark unclear photos as Review. Keep near-duplicates in the same split. For clear photos, derive expected status from the actual counts. Label each photo before running the detector.
4. **Backend and thresholds.** Run the rule tests. Inspect detections on the 10 development photos. Initial thresholds are 0.25 for possible objects and 0.60 for counted objects. Any relevant borderline box or an incomplete view triggers Review. With no relevant boxes, request a retake. Otherwise, report missing and excess quantities, or Ready when all counts match. Photograph a missing-fork case and a partially hidden fork to check how the thresholds behave. Freeze thresholds and model version before testing.
5. **Frontend integration.** Start Streamlit. Try a JPG, PNG, rotated phone image and invalid file. Confirm the view checkbox accurately reflects the image. Verify the displayed count and highlighted boxes agree. Try a second image and confirm the old result disappears. Capture a screenshot of each decision state.
6. **Held-out evaluation.** For each held-out photo, record accepted counts, predicted status and runtime. Count accuracy = clear photos with all three counts correct / all clear photos. Decision accuracy = correctly classified photos / all 30. Record how often a deficient setting is marked Ready. Report numerator and denominator for every metric. Time model inference after one warm-up. Targets: at least 85% exact count accuracy, at least 90% decision accuracy, zero false Ready on the test set, and median inference under 2 s on the demo laptop. If a target is missed, report it with a concrete example. Document operator visibility input separately from model performance.
7. **Final hand-in.** From a clean environment, install and run the README commands. Record a 2-minute walkthrough: show the full setting, remove one spoon, add an extra cup, and crop the photo. Narrate the count and action for each. End with the held-out metrics and one failure. Add the demo link, screenshots, measured results and limitations to the README. Verify the link opens for the instructor. Tag the tested commit v1.0 and submit the repository and demo as directed by the course.

## Git checkpoints
After each verified milestone, review git status and git diff, stage the relevant files, commit with the indicated message and run git push origin main. Keep photos, virtual environments and model weights out of commits.
| Checkpoint | Commit message | Evidence before pushing |
|---|---|---|
| Proposal | docs: define place-setting checker and acceptance criteria | One-page PDF and manual |
| Backend | feat: classify place settings from detections | Rule tests pass |
| Interface | feat: inspect a place setting from one photo | Upload and counts work locally |
| Evaluation | eval: report held-out counts and decisions | Results CSV and errors reviewed |
| Release | docs: add reproducible setup and demo | Fresh run and accessible video |

## Resume work
Starting checkpoint: proposal, starter backend, frontend and rule tests prepared. The first field task is to collect the 10 development photos, set up the environment and run one photo end to end. GitHub publication, real-image inference, held-out metrics, video and course submission need confirmation. At the end of each session record the date, last verified commit, checks run and next unfinished action here. In a future chat ask to open the PlaceCheck Master Manual and resume from the last verified checkpoint.

## Final implementation checkpoint — December 1, 2026
The README supersedes the earlier planning checklist for project status. The package now includes the backend, frontend, four passing tests, a 40-image COCO benchmark, per-image results and a captioned walkthrough. The original phone-photo evaluation was replaced by the whole-image COCO benchmark. See evaluation/RESULTS.md for measured outcomes. GitHub publication and course submission are separate from this package.
