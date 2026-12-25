"""Optional OCR adapter using a locally installed Tesseract executable."""

from __future__ import annotations

from dataclasses import dataclass
import os
import shutil

from PIL import Image, ImageOps, ImageEnhance


class OCRUnavailableError(RuntimeError):
    pass


@dataclass(frozen=True)
class OCRResult:
    text: str
    confidence: float | None
    word_count: int


def _mean_confidence(values: list[float]) -> float | None:
    """Average valid Tesseract word confidences (0-100)."""
    valid = [float(value) for value in values if float(value) >= 0]
    if not valid:
        return None
    return sum(valid) / len(valid)


def read_text_details(image: Image.Image) -> OCRResult:
    """Return recognised text and a rough mean word confidence.

    Tesseract confidence is an engine score, not a calibrated probability. It is
    used only to decide whether to ask for a recapture/confirmation.
    """
    try:
        import pytesseract
        from pytesseract import Output
    except ImportError as exc:
        raise OCRUnavailableError(
            "Python OCR support is missing. Install the project requirements first."
        ) from exc

    configured_path = os.getenv("TESSERACT_CMD")
    executable = configured_path or shutil.which("tesseract")
    if not executable:
        raise OCRUnavailableError(
            "Tesseract OCR is not installed or is not on PATH. Install the Tesseract "
            "application, reopen the terminal, and try again."
        )
    pytesseract.pytesseract.tesseract_cmd = executable

    prepared = ImageOps.grayscale(image.convert("RGB"))
    prepared = ImageEnhance.Contrast(prepared).enhance(1.6)
    prepared = ImageOps.autocontrast(prepared)
    try:
        data = pytesseract.image_to_data(
            prepared,
            config="--oem 3 --psm 6",
            output_type=Output.DICT,
        )
        words: list[str] = []
        confidences: list[float] = []
        for token, raw_confidence in zip(data.get("text", []), data.get("conf", [])):
            token = str(token).strip()
            try:
                score = float(raw_confidence)
            except (TypeError, ValueError):
                score = -1
            if token and score >= 0:
                words.append(token)
                confidences.append(score)

        text = " ".join(words).strip()
        return OCRResult(
            text=text,
            confidence=_mean_confidence(confidences),
            word_count=len(words),
        )
    except OCRUnavailableError:
        raise
    except Exception as exc:
        raise OCRUnavailableError(f"Tesseract could not process this image: {exc}") from exc


def read_text(image: Image.Image) -> str:
    """Compatibility helper for callers that only need the extracted text."""
    return read_text_details(image).text
