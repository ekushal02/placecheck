"""Tableware detection and conservative, fixed-camera count transitions."""
from collections import defaultdict
from math import dist, hypot, pi

import cv2
import numpy as np

from backend.rules import ACCEPTED, Detection

ITEMS = ("cup", "fork", "spoon", "knife", "plate", "bowl", "wine glass", "bottle")


def rim_candidates(image):
    """Find large, nearly circular rims in a reasonably overhead view."""
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    scale = min(1, 800 / max(gray.shape))
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale)
    smooth = cv2.GaussianBlur(gray, (5, 5), 1.5)
    edges = cv2.Canny(smooth, 30, 90)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    rims = []
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if len(contour) < 12:
            continue
        (x, y), (minor, major), angle = cv2.fitEllipse(contour)
        if not 0.24 * min(gray.shape) <= minor <= major <= min(gray.shape):
            continue
        if minor / major < 0.77 or cv2.contourArea(contour) < 0.88 * pi * minor * major / 4:
            continue
        if any(dist((x, y), center) < major * 0.4 for center in rims):
            continue
        rims.append((x, y))
        left, top, w, h = cv2.boundingRect(contour)
        yield Detection("plate", 1.0, tuple(round(v / scale) for v in (left, top, left+w, top+h)))


def tableware(model, image, plates=True, *, imgsz=640):
    result = model.predict(image, imgsz=imgsz, conf=0.25, verbose=False)[0]
    boxes = []
    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        if name in ITEMS:
            coords = tuple(round(v) for v in box.xyxy[0].tolist())
            boxes.append(Detection(name, box.conf.item(), coords))
    if plates and "plate" not in result.names.values():
        boxes.extend(rim_candidates(image))
    return boxes


class Tracker:
    """Commit equal counts after three observations. Ignore ambiguous classes."""
    def __init__(self, items):
        self.items = items
        self.positions = {}
        self.pending = {}
        self.repeats = defaultdict(int)
        self.moving = defaultdict(int)

    def observe(self, boxes, size):
        events = []
        width, height = size
        ambiguous = set()
        centers = defaultdict(list)
        for box in boxes:
            if box.confidence < ACCEPTED:
                ambiguous.add(box.label)
                continue
            x, y, right, bottom = box.box
            centers[box.label].append(((x+right)/2, (y+bottom)/2))
        for item in self.items:
            points = centers[item]
            count = len(points)
            old = self.positions.get(item)
            if item in ambiguous:
                self.repeats[item] = self.moving[item] = 0
                continue
            if old is None or len(old) != count:
                self.moving[item] = 0
                if self.pending.get(item) != count:
                    self.pending[item] = count
                    self.repeats[item] = 0
                self.repeats[item] += 1
                if self.repeats[item] >= 3:
                    if old is None:
                        events.append((item, "baseline", count, count))
                    else:
                        delta = count - len(old)
                        events.append((item, "added" if delta > 0 else "removed", abs(delta), count))
                    self.positions[item] = points
                    self.repeats[item] = 0
                continue
            self.repeats[item] = 0
            # Match by nearest old location. Require a large displacement sustained over time.
            threshold = 0.12 * hypot(width, height)
            displaced = sum(all(dist(point, prior) > threshold for prior in old) for point in points)
            self.moving[item] = self.moving[item] + 1 if displaced else 0
            if self.moving[item] >= 3:
                events.append((item, "shifted", displaced, count))
                self.positions[item] = points
                self.moving[item] = 0
        return events, ambiguous
