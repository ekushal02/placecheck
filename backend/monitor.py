"""A single background reader keeps recording when the browser is idle."""
import threading
import time
import uuid

import cv2
from PIL import Image, ImageDraw
from ultralytics import YOLO

from backend.history import record
from backend.rules import ACCEPTED
from backend.tableware import ITEMS, Tracker, tableware


class Monitor:
    def __init__(self):
        self.lock = threading.Lock()
        self.stop_signal = threading.Event()
        self.thread = None
        self.snapshot = {}
        self.station = None
        self.error = ""

    def active(self):
        return self.thread is not None and self.thread.is_alive()

    def start(self, station, index, plates, weights):
        with self.lock:
            if self.active():
                return
            self.station = station
            self.weights = weights
            self.run_id = uuid.uuid4().hex
            self.error = ""
            self.snapshot = {}
            self.stop_signal.clear()
            self.thread = threading.Thread(target=self._run, args=(index, plates, weights), daemon=True)
            self.thread.start()

    def stop(self):
        self.stop_signal.set()
        if self.thread:
            self.thread.join(timeout=4)

    def _run(self, index, plates, weights):
        camera = None
        try:
            model = YOLO(weights)
            labels = set(model.names.values())
            items = [k for k in ITEMS if k in labels or (k == "plate" and plates)]
            if not items:
                raise ValueError("The model has no recognized tableware classes.")
            tracker = Tracker(items)
            camera = cv2.VideoCapture(index, cv2.CAP_V4L2)
            if not camera.isOpened():
                raise RuntimeError("Camera unavailable. Close other camera tabs and check /dev/video devices.")
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while not self.stop_signal.is_set():
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Camera disconnected. Reconnect it and start a new session.")
                stamp = time.time()
                image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                start = time.perf_counter()
                boxes = tableware(model, image, plates)
                ms = round((time.perf_counter() - start) * 1000)
                events, uncertain = tracker.observe(boxes, image.size)
                record(self.station, self.run_id, stamp, events)
                draw = ImageDraw.Draw(image)
                for box in boxes:
                    color = "#007659" if box.confidence >= ACCEPTED else "#ff9d00"
                    draw.rectangle(box.box, outline=color, width=3)
                    score = "rim" if box.label == "plate" and "plate" not in labels else f"{box.confidence:.0%}"
                    draw.text(box.box[:2], f"{box.label} {score}", fill="white", stroke_width=2, stroke_fill="black")
                pending = {k for k in items if tracker.repeats[k] or k in uncertain}
                self.snapshot = dict(image=image, stamp=stamp, device=str(model.predictor.device),
                                     ms=ms, items=items, pending=pending,
                                     counts={k:len(v) for k,v in tracker.positions.items() if k not in pending})
                self.stop_signal.wait(0.35)
        except Exception as exc:
            self.error = str(exc)
        finally:
            if camera is not None:
                camera.release()
