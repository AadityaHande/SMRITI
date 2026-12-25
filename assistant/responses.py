"""Evidence-grounded spoken responses for SMRITI."""

from __future__ import annotations

from collections import Counter

from vision.detector import Detection
from vision.direction import direction_phrase
from vision.ocr import OCRResult


DISPLAY_NAMES = {
    "bottle": "bottle",
    "chair": "chair",
    "backpack": "backpack",
    "laptop": "laptop",
    "cup": "cup",
    "dining table": "table",
    "cell phone": "mobile phone",
    "book": "book",
    "person": "person",
    "handbag": "handbag",
    "suitcase": "suitcase",
    "tv": "TV or monitor",
    "remote": "remote control",
    "keyboard": "keyboard",
    "mouse": "mouse",
}


def object_response(detections: list[Detection], target_label: str | None = None) -> str:
    """Create a short response based only on retained detections."""
    if target_label:
        matches = [item for item in detections if item.label == target_label]
        name = DISPLAY_NAMES.get(target_label, target_label)
        if not matches:
            return (
                f"I could not identify a {name} in this image. Please change the camera angle "
                "or capture again. I cannot confirm that the object is absent."
            )
        locations = [direction_phrase(item.direction) for item in matches[:2]]
        if len(locations) == 1:
            return f"A {name} appears {locations[0]}."
        return f"I detected {len(matches)} {name}s: one {locations[0]} and another {locations[1]}."

    if not detections:
        return (
            "I could not identify supported objects in this image. Please try another capture. "
            "This does not mean the area is clear."
        )

    parts: list[str] = []
    seen: Counter[str] = Counter()
    for item in detections:
        if seen[item.label] >= 2 or len(parts) >= 4:
            continue
        seen[item.label] += 1
        name = DISPLAY_NAMES.get(item.label, item.label)
        parts.append(f"a {name} {direction_phrase(item.direction)}")

    if len(parts) == 1:
        return f"I detected {parts[0]}."
    return "I detected " + "; ".join(parts[:-1]) + "; and " + parts[-1] + "."


def scene_response(detections: list[Detection]) -> str:
    """Summarise a few detected objects without inventing scene details."""
    if not detections:
        return (
            "I could not identify supported objects in this image. Please try another capture. "
            "I cannot determine whether the area is clear."
        )
    counts = Counter(item.label for item in detections)
    names = [
        f"{count} {DISPLAY_NAMES.get(label, label)}{'s' if count != 1 else ''}"
        for label, count in counts.most_common(5)
    ]
    return "I can identify these objects: " + ", ".join(names) + "."


def ocr_response(text: str, confidence: float | None = None) -> str:
    """Return OCR speech only when text has enough supporting engine confidence."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return "I could not read clear text. Please hold the camera steady and capture again."
    if confidence is not None and confidence < 45:
        return (
            "The text is not clear enough for me to read reliably. Please move closer, "
            "reduce the camera angle and capture again."
        )
    if confidence is not None and confidence < 65:
        return "I may not have read every word correctly. Please check this text: " + cleaned
    return "The visible text reads: " + cleaned
