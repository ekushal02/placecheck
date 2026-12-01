"""Reproduce the whole-image COCO benchmark from the project root."""
import csv
import io
import statistics
import time
from pathlib import Path
from urllib.request import urlopen

from PIL import Image
from ultralytics import YOLO
from backend.rules import TARGETS, assess
from backend.detector import detect

def main():
    root = Path(__file__).resolve().parents[1]
    folder = root / "evaluation"
    model = YOLO(str(root / "yolov8n.pt"))
    rows = []
    with (folder / "manifest.csv").open() as handle:
        manifest = list(csv.DictReader(handle))
    for item in manifest:
        filename = f"{int(item['id']):012d}.jpg"
        path = root / "data/coco" / filename
        if path.exists():
            raw = path.read_bytes()
        else:
            with urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2017/" + filename, timeout=60) as response:
                raw = response.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        if not rows:
            detect(model, image)
        start = time.perf_counter()
        boxes = detect(model, image)
        elapsed = time.perf_counter() - start
        status, actions, counts = assess(boxes, True)
        expected = "Ready" if all(int(item[k]) == 1 for k in TARGETS) else "Adjust"
        rows.append({**item, **{"pred_"+k:v for k,v in counts.items()}, "expected":expected,
                     "predicted":status,"exact":all(counts[k]==int(item[k]) for k in TARGETS),
                     "seconds":round(elapsed,4),"action":" ".join(actions)})
    with (folder / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# PlaceCheck results", "", "Whole-image benchmark on selected COCO 2017 validation scenes. Counts use non-crowd annotations. The complete-view input was held true to evaluate model-driven decisions. Group dining, cropped images and clutter are included. This measures agreement with an image-wide checklist; it does not establish single-station accuracy.", "", "| Split | Decisions correct | Exact counts | Deficient marked Ready | Median warm inference |", "|---|---:|---:|---:|---:|"]
    for split in ("dev","test"):
        group = [r for r in rows if r["split"] == split]
        deficient = [r for r in group if r["expected"] == "Adjust"]
        lines.append(f"| {split} | {sum(r['expected']==r['predicted'] for r in group)}/{len(group)} | {sum(r['exact'] for r in group)}/{len(group)} | {sum(r['predicted']=='Ready' for r in deficient)}/{len(deficient)} | {statistics.median(r['seconds'] for r in group):.3f} s |")
    (folder / "RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))

if __name__ == "__main__":
    main()
