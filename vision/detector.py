"""Local YOLO object detection for SMRITI."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "weights" / "yolov8n.pt"

SUPPORTED_TARGETS: dict[str, str] = {
    "Water bottle": "bottle",
    "Chair": "chair",
    "Backpack": "backpack",
    "Laptop": "laptop",
    "Cup": "cup",
    "Table": "dining table",
    "Mobile phone": "cell phone",
    "Book": "book",
    "Person": "person",
    "Handbag": "handbag",
    "Suitcase": "suitcase",
    "TV / Monitor": "tv",
    "Remote control": "remote",
    "Keyboard": "keyboard",
    "Mouse": "mouse",
    "Bicycle": "bicycle",
    "Car": "car",
    "Motorcycle": "motorcycle",
    "Bus": "bus",
    "Truck": "truck",
    "Bench": "bench",
    "Potted plant": "potted plant",
}


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    center_x: float
    center_y: float
    direction: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelUnavailableError(RuntimeError):
    """Raised when local model weights or the inference package are unavailable."""


def load_model(model_path: str | None = None):
    """Load YOLO from a local weights file; no model is downloaded by the app."""
    selected = Path(model_path or os.getenv("SMRITI_YOLO_MODEL", str(DEFAULT_MODEL_PATH))).expanduser()
    if not selected.is_absolute():
        selected = (PROJECT_ROOT / selected).resolve()
    if not selected.is_file():
        raise ModelUnavailableError(
            "The object-detection model file is missing. Place the YOLO weights file "
            "at weights/yolov8n.pt and restart SMRITI."
        )
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise ModelUnavailableError(
            "The object-detection package is not installed. Run setup_windows.bat first."
        ) from exc
    try:
        return YOLO(str(selected))
    except Exception as exc:
        raise ModelUnavailableError(f"The local object-detection model could not be loaded: {exc}") from exc


def run_detection(
    image: Image.Image,
    model: Any,
    confidence_threshold: float = 0.35,
    target_label: str | None = None,
    device: str | int = "cpu",
    image_size: int = 640,
) -> list[Detection]:
    """Detect supported objects and assign an image-relative position."""
    import numpy as np
    from vision.direction import image_sector

    rgb = image.convert("RGB")
    width, _height = rgb.size
    results = model.predict(
        source=np.asarray(rgb),
        conf=float(confidence_threshold),
        device=device,
        imgsz=int(image_size),
        verbose=False,
    )
    if not results:
        return []

    result = results[0]
    boxes = getattr(result, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return []

    names = result.names
    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()
    classes = boxes.cls.cpu().numpy()
    supported_labels = set(SUPPORTED_TARGETS.values())
    detections: list[Detection] = []

    for coords, score, class_id in zip(xyxy, scores, classes):
        label = names[int(class_id)] if isinstance(names, dict) else names[int(class_id)]
        if label not in supported_labels:
            continue
        if target_label and label != target_label:
            continue
        x1, y1, x2, y2 = (float(value) for value in coords)
        center_x = (x1 + x2) / 2.0
        center_y = (y1 + y2) / 2.0
        detections.append(
            Detection(
                label=str(label),
                confidence=float(score),
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                center_x=center_x,
                center_y=center_y,
                direction=image_sector(center_x, width),
            )
        )
    detections.sort(key=lambda item: item.confidence, reverse=True)
    return detections
