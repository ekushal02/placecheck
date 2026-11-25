from backend.rules import Detection, POSSIBLE, TARGETS


def detect(model, image):
    result = model.predict(image, conf=POSSIBLE, verbose=False)[0]
    detections = []
    for box in result.boxes:
        label = result.names[int(box.cls.item())]
        if label in TARGETS:
            coords = tuple(round(v) for v in box.xyxy[0].tolist())
            detections.append(Detection(label, box.conf.item(), coords))
    return detections
