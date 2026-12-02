"""Capture a single frame from a camera attached to the inference host."""
from pathlib import Path
import platform

import cv2
from PIL import Image


def hardware_name():
    model = Path("/proc/device-tree/model")
    if model.is_file():
        return model.read_bytes().rstrip(b"\x00").decode(errors="replace")
    return platform.node() or platform.machine()


def capture_frame(index):
    camera = cv2.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise RuntimeError("Camera unavailable. Check the USB connection and device permissions.")
        success, frame = camera.read()
        if not success or frame is None:
            raise RuntimeError("The camera opened but returned no frame. Try another capture.")
        return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        camera.release()
