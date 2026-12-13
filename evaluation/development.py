"""Optional development sweep. Requires the 10 dev images and five Ultralytics models."""
import csv
from pathlib import Path
from PIL import Image
from ultralytics import YOLO
from backend.rules import TARGETS, assess
from backend.tableware import tableware


def main():
    with open("evaluation/manifest.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "dev"]
    assert len(rows) == 10
    with open("evaluation/development_grid.csv","w",newline="") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(["model","imgsz","threshold","exact","absolute_error","correct","false_ready","true_ready"])
        for name in ("yolo11m","yolo11x","yolov8m","yolov8n","yolov8s"):
            detector = YOLO(name+".pt")
            for size in (640,960):
                cache = []
                for row in rows:
                    photo = Path("data/coco") / f"{int(row['id']):012d}.jpg"
                    boxes = tableware(detector,Image.open(photo).convert("RGB"),False,imgsz=size)
                    cache.append((row,boxes))
                for threshold in (.4,.5,.6):
                    exact = error = correct = false_ready = true_ready = 0
                    for row,boxes in cache:
                        status,_,counts = assess(boxes,True,accepted=threshold)
                        delta = sum(abs(int(row[k])-counts[k]) for k in TARGETS)
                        expected = "Ready" if all(int(row[k])==1 for k in TARGETS) else "Adjust"
                        exact += delta == 0
                        error += delta
                        correct += status == expected
                        false_ready += status == "Ready" and expected != "Ready"
                        true_ready += status == expected == "Ready"
                    writer.writerow([name,size,threshold,exact,error,correct,false_ready,true_ready])


if __name__ == "__main__":
    main()
