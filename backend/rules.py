from dataclasses import dataclass

TARGETS = ("cup", "fork", "spoon")
POSSIBLE = 0.25
ACCEPTED = 0.60


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    box: tuple[int, int, int, int]


def assess(detections, complete_view, *, accepted=ACCEPTED):
    counts = dict.fromkeys(TARGETS, 0)
    uncertain = []
    for detection in detections:
        if detection.label not in counts:
            continue
        if detection.confidence >= accepted:
            counts[detection.label] += 1
        elif detection.confidence >= POSSIBLE:
            uncertain.append(f"{detection.label} ({detection.confidence:.0%})")

    reasons = []
    if not complete_view:
        reasons.append("The entire setting was not confirmed visible.")
    if uncertain:
        reasons.append("Possible items below the counting threshold: " + ", ".join(uncertain) + ".")
    elif not any(counts.values()):
        reasons.append("No checklist item was confidently detected.")
    if reasons:
        return "Review", reasons + ["Retake a clear overhead photo of the entire setting."], counts

    actions = []
    for label, count in counts.items():
        if count == 0:
            actions.append(f"Check for one missing {label}.")
        elif count > 1:
            actions.append(f"Remove {count - 1} extra {label}(s) after checking the photo.")
    if actions:
        return "Adjust", actions, counts
    return "Ready", ["The setting matches the checklist."], counts
