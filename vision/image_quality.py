"""Lightweight capture-quality checks. Scores are advisory, not guarantees."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class QualityReport:
    warnings: tuple[str, ...]
    blocking_warnings: tuple[str, ...]
    width: int
    height: int
    brightness: float
    sharpness: float


def assess_image(image: Image.Image) -> QualityReport:
    """Check image size, average brightness, and approximate blur.

    Ordinary warnings do not stop processing. Severe capture problems trigger
    a recapture response rather than a potentially misleading model result.
    Thresholds are heuristics and should be evaluated on the target camera.
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    array = np.asarray(rgb)
    gray = cv2.cvtColor(array, cv2.COLOR_RGB2GRAY)

    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    warnings: list[str] = []
    blocking_warnings: list[str] = []

    if width < 320 or height < 240:
        warnings.append("The image is small. Move closer or use a higher-resolution capture.")
    if width < 160 or height < 120:
        blocking_warnings.append("The captured image is too small to analyse reliably.")

    if brightness < 35:
        warnings.append("The image looks quite dark. Add light and capture again.")
    elif brightness > 225:
        warnings.append("The image looks very bright. Reduce glare and capture again.")
    if brightness < 12:
        blocking_warnings.append("The image is too dark to analyse reliably.")
    elif brightness > 248:
        blocking_warnings.append("The image is overexposed. Reduce glare and capture again.")

    if sharpness < 25:
        warnings.append("The image may be blurry. Hold the camera steady and capture again.")
    if sharpness < 6:
        blocking_warnings.append("The image appears severely blurred or lacks visible detail.")

    return QualityReport(
        warnings=tuple(warnings),
        blocking_warnings=tuple(blocking_warnings),
        width=width,
        height=height,
        brightness=brightness,
        sharpness=sharpness,
    )
