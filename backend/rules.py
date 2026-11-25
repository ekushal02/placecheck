from dataclasses import dataclass

TARGETS = ("cup", "fork", "spoon")
POSSIBLE = 0.25
ACCEPTED = 0.60


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


def assess(detections, complete_view):
    counts = dict.fromkeys(TARGETS, 0)
    uncertain = False
    for detection in detections:
        if detection.label not in counts:
            continue
        if detection.confidence >= ACCEPTED:
            counts[detection.label] += 1
        elif detection.confidence >= POSSIBLE:
            uncertain = True

    if not complete_view or uncertain or not any(counts.values()):
        return "Review", ["Retake a clear overhead photo of the entire setting."], counts

    actions = []
    for label, count in counts.items():
        if count == 0:
            actions.append(f"Check for one missing {label}.")
        elif count > 1:
            actions.append(f"Remove {count - 1} extra {label}(s) after checking the photo.")
    if actions:
        return "Adjust", actions, counts
    return "Ready", ["The setting matches the checklist."], counts
