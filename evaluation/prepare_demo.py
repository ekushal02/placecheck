"""Restore the Git-ignored example and YOLO weights in a fresh clone."""
from pathlib import Path
from urllib.request import urlopen
from PIL import Image
from ultralytics import YOLO

if __name__ == "__main__":
    image = Path("data/coco/000000463527.jpg")
    if not image.exists():
        image.parent.mkdir(exist_ok=True, parents=True)
        temporary = image.with_suffix(".part")
        with urlopen("https://s3.amazonaws.com/images.cocodataset.org/val2017/" + image.name, timeout=60) as response:
            temporary.write_bytes(response.read())
        with Image.open(temporary) as photo:
            photo.verify()
        temporary.replace(image)
    YOLO("yolov8n.pt")
    YOLO("yolov8s.pt")
    print("Example and model are ready.")
