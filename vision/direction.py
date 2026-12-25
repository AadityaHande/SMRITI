"""Image-relative direction helpers for SMRITI.

These directions describe where an object appears in the camera image. They are
NOT physical distance, body-relative orientation, path-clearance, or safety data.
"""

from __future__ import annotations


def image_sector(center_x: float, image_width: int) -> str:
    """Return left, centre, or right based on the horizontal image thirds."""
    if image_width <= 0:
        raise ValueError("image_width must be greater than zero")
    if not 0 <= center_x <= image_width:
        raise ValueError("center_x must fall within the image width")

    fraction = center_x / image_width
    if fraction < 1 / 3:
        return "left"
    if fraction > 2 / 3:
        return "right"
    return "centre"


def direction_phrase(sector: str) -> str:
    """Return a plain-language, image-relative direction phrase."""
    phrases = {
        "left": "near the left side of the image",
        "centre": "near the centre of the image",
        "right": "near the right side of the image",
    }
    try:
        return phrases[sector]
    except KeyError as exc:
        raise ValueError(f"Unsupported image sector: {sector}") from exc
