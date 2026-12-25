"""Gemini-powered image understanding for SMRITI.

All image-analysis tasks use Gemini in this demo build. YOLO remains in the
repository as an optional/local research path, but is not imported or executed
by the Streamlit application.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
MAX_IMAGE_SIDE = 1600
MAX_IMAGE_BYTES = 4_000_000


class GeminiUnavailableError(RuntimeError):
    """Raised when Gemini cannot complete or validate an image request."""


RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {
            "type": "string",
            "enum": ["found", "not_found", "uncertain", "ok"],
        },
        "target": {"type": "string"},
        "objects": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "position": {
                        "type": "string",
                        "enum": ["left", "centre", "right", "unknown"],
                    },
                    "description": {"type": "string"},
                },
                "required": ["name", "position", "description"],
            },
        },
        "visible_text": {"type": "string"},
        "spoken_response": {"type": "string"},
    },
    "required": ["status", "target", "objects", "visible_text", "spoken_response"],
}


def get_api_key() -> str:
    """Read the key from the environment or Streamlit secrets."""
    key = os.getenv("GEMINI_API_KEY", "").strip()
    if key:
        return key
    try:
        import streamlit as st

        return str(st.secrets.get("GEMINI_API_KEY", "")).strip()
    except Exception:
        return ""


def get_model_name() -> str:
    """Read model override from the environment or Streamlit secrets."""
    model = os.getenv("GEMINI_MODEL", "").strip()
    if not model:
        try:
            import streamlit as st

            model = str(st.secrets.get("GEMINI_MODEL", "")).strip()
        except Exception:
            model = ""
    selected = model or DEFAULT_GEMINI_MODEL
    if not re.fullmatch(r"[A-Za-z0-9._-]+", selected):
        raise GeminiUnavailableError("The configured Gemini model name is invalid.")
    return selected


def _image_as_jpeg(image: Image.Image) -> bytes:
    prepared = image.convert("RGB")
    prepared.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
    buffer = io.BytesIO()
    prepared.save(buffer, format="JPEG", quality=86, optimize=True)
    content = buffer.getvalue()
    if len(content) > MAX_IMAGE_BYTES:
        buffer = io.BytesIO()
        prepared.save(buffer, format="JPEG", quality=72, optimize=True)
        content = buffer.getvalue()
    if len(content) > MAX_IMAGE_BYTES:
        raise GeminiUnavailableError("This image is too large to send. Upload a smaller image.")
    return content


def _prompt_for(task: str, target: str | None) -> str:
    common = (
        "You are SMRITI, an image-understanding assistant for blind and low-vision users. "
        "Inspect the provided image carefully. Return only JSON matching the supplied schema. "
        "Do not invent objects or text. If uncertain, say so. Keep the spoken response concise, "
        "natural and suitable for text-to-speech. Use left, centre or right only as approximate "
        "horizontal positions within the image, never as physical directions or distances. "
        "Do not infer that a route is clear, describe a path as safe, give road-crossing advice, "
        "identify a person's identity, or claim physical distance. Include only clearly visible objects."
    )
    if task == "find_object":
        wanted = (target or "the requested object").strip()
        return (
            common
            + f" The user's selected target is: {wanted!r}. Set status to 'found' only when the "
            "target is clearly visible. Set it to 'not_found' only when the image clearly does not "
            "show it. Use 'uncertain' when visibility, identity or occlusion makes the answer unclear. "
            "List the target in objects when found. You may include a few other clearly relevant "
            "visible objects, but prioritise the requested target. target must repeat the selected target. "
            "For not_found or uncertain, spoken_response must explain that the image does not let "
            "SMRITI confirm the target and suggest a clearer angle or recapture. visible_text must be empty."
        )
    if task == "describe_objects":
        return (
            common
            + " Identify up to 12 clearly visible everyday objects. Give each an approximate "
            "left/centre/right image position and a short visual description. Set status to 'ok' "
            "when at least one object is confidently identified, otherwise 'uncertain'. target must "
            "be an empty string and visible_text must be empty. In spoken_response, mention the "
            "most useful objects in no more than two short sentences."
        )
    if task == "read_text":
        return (
            common
            + " Read the clearly visible printed or displayed text in the image. Preserve wording, "
            "numbers and punctuation as accurately as possible. Do not guess obscured or unreadable "
            "words; mark them as [unclear] in visible_text where needed. target must be an empty "
            "string and objects must be an empty array. Put the extracted text in visible_text. "
            "spoken_response should introduce and read the extracted text. If no readable text is "
            "visible, set status to 'uncertain', leave visible_text empty, and ask the user to capture "
            "the text more clearly."
        )
    raise GeminiUnavailableError("This SMRITI task is not supported.")


def _extract_response_text(payload: dict[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    for candidate in candidates:
        content = candidate.get("content") or {}
        parts = content.get("parts") or []
        pieces = [str(part.get("text", "")) for part in parts if part.get("text")]
        combined = "".join(pieces).strip()
        if combined:
            return combined
    prompt_feedback = payload.get("promptFeedback") or {}
    block_reason = prompt_feedback.get("blockReason")
    if block_reason:
        raise GeminiUnavailableError(f"Gemini could not analyse this image ({block_reason}).")
    raise GeminiUnavailableError("Gemini returned an empty response. Please try another image.")


def _clean_json_text(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start >= 0 and end > start:
        return cleaned[start : end + 1]
    return cleaned


TARGET_ALIASES: dict[str, set[str]] = {
    "water bottle": {"water bottle", "bottle", "plastic bottle", "drink bottle"},
    "chair": {"chair", "office chair", "seat"},
    "backpack": {"backpack", "rucksack", "school bag"},
    "laptop": {"laptop", "notebook computer"},
    "cup": {"cup", "mug"},
    "table": {"table", "dining table"},
    "mobile phone": {"mobile phone", "cell phone", "phone", "smartphone"},
    "book": {"book", "notebook"},
    "person": {"person", "people", "human"},
    "handbag": {"handbag", "purse", "bag"},
    "suitcase": {"suitcase", "luggage"},
    "tv / monitor": {"tv", "monitor", "television", "display", "screen"},
    "remote control": {"remote", "remote control"},
    "keyboard": {"keyboard"},
    "mouse": {"mouse", "computer mouse"},
    "bicycle": {"bicycle", "bike"},
    "car": {"car", "automobile"},
    "motorcycle": {"motorcycle", "motorbike"},
    "bus": {"bus"},
    "truck": {"truck"},
    "bench": {"bench"},
    "potted plant": {"potted plant", "plant", "indoor plant"},
}


def _target_matches(target: str, object_name: str) -> bool:
    target_key = " ".join(target.casefold().split())
    object_key = " ".join(object_name.casefold().split())
    aliases = TARGET_ALIASES.get(target_key, {target_key})
    return any(alias == object_key or alias in object_key or object_key in alias for alias in aliases)


def _validate_result(data: Any, task: str, target: str | None) -> dict[str, Any]:
    if not isinstance(data, dict):
        raise GeminiUnavailableError("Gemini returned an invalid JSON object. Please try again.")

    status = str(data.get("status", "uncertain")).lower()
    if status not in {"found", "not_found", "uncertain", "ok"}:
        status = "uncertain"

    objects: list[dict[str, str]] = []
    raw_objects = data.get("objects", [])
    if isinstance(raw_objects, list):
        for item in raw_objects[:12]:
            if not isinstance(item, dict):
                continue
            name = " ".join(str(item.get("name", "")).split())[:80]
            if not name:
                continue
            position = str(item.get("position", "unknown")).lower()
            if position not in {"left", "centre", "right", "unknown"}:
                position = "unknown"
            description = " ".join(str(item.get("description", "")).split())[:180]
            objects.append({"name": name, "position": position, "description": description})

    visible_text = str(data.get("visible_text", "")).strip()[:5000]
    spoken_response = " ".join(str(data.get("spoken_response", "")).split())[:1200]
    if task == "find_object":
        selected = (target or "requested object").strip()
        matching = [obj for obj in objects if _target_matches(selected, obj["name"])]
        if status == "found" and not matching:
            status = "uncertain"
        if status == "found" and not spoken_response:
            spoken_response = f"I can see a {selected} in the image."
        if status == "not_found" and not spoken_response:
            spoken_response = f"I cannot confirm a {selected} in this image. Please try another angle."
        if status == "uncertain" and not spoken_response:
            spoken_response = f"I am not sure whether a {selected} is visible. Please capture the image again from a clearer angle."
        visible_text = ""
    elif task == "describe_objects":
        visible_text = ""
        if not objects:
            status = "uncertain"
            spoken_response = spoken_response or "I could not confidently identify objects in this image. Please try another capture."
        else:
            status = "ok"
            if not spoken_response:
                names = ", ".join(obj["name"] for obj in objects[:5])
                spoken_response = f"I can see {names}."
    elif task == "read_text":
        objects = []
        if not visible_text:
            status = "uncertain"
            spoken_response = spoken_response or "I could not read clear text. Please move closer and capture again."
        else:
            status = "ok"
            if not spoken_response:
                spoken_response = "The visible text reads: " + visible_text

    if not spoken_response:
        raise GeminiUnavailableError("Gemini returned no spoken response. Please try again.")

    return {
        "status": status,
        "target": (target or "") if task == "find_object" else "",
        "objects": objects,
        "visible_text": visible_text,
        "spoken_response": spoken_response,
    }


def analyze_image_with_gemini(
    image: Image.Image,
    task: str,
    api_key: str,
    target: str | None = None,
    model: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Send one user-selected image to Gemini and return validated JSON."""
    if not api_key or not api_key.strip():
        raise GeminiUnavailableError(
            "Gemini API key is missing. Add GEMINI_API_KEY to .streamlit/secrets.toml or enter it in Preferences."
        )

    selected_model = (model or get_model_name()).strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", selected_model):
        raise GeminiUnavailableError("The configured Gemini model name is invalid.")

    encoded_image = base64.b64encode(_image_as_jpeg(image)).decode("ascii")
    prompt = _prompt_for(task, target)
    request_body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": encoded_image}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.1,
            "maxOutputTokens": 1200,
            "responseMimeType": "application/json",
            "responseJsonSchema": RESPONSE_SCHEMA,
        },
    }
    request = Request(
        f"{GEMINI_API_BASE}/{selected_model}:generateContent",
        data=json.dumps(request_body).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key.strip(),
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=timeout) as response:
            response_payload = json.loads(response.read().decode("utf-8"))
        raw_text = _extract_response_text(response_payload)
        parsed = json.loads(_clean_json_text(raw_text))
        return _validate_result(parsed, task, target)
    except HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
            detail = str((body.get("error") or {}).get("message", ""))[:260]
        except Exception:
            detail = ""
        if exc.code in (401, 403):
            message = "Gemini rejected the API key or its permissions. Check the key in Google AI Studio."
        elif exc.code == 404:
            message = f"Gemini model '{selected_model}' was not found or is not available to this API key. Check GEMINI_MODEL."
        elif exc.code == 429:
            message = "Gemini quota or rate limit reached. Check the API project's limits and billing."
        elif exc.code >= 500:
            message = "Gemini is temporarily unavailable. Please try again."
        else:
            message = f"Gemini request failed (HTTP {exc.code})."
        if detail and exc.code not in (401, 403):
            message += f" Details: {detail}"
        raise GeminiUnavailableError(message) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise GeminiUnavailableError("Gemini could not be reached. Check the internet connection and try again.") from exc
    except (json.JSONDecodeError, UnicodeDecodeError, KeyError, TypeError, ValueError) as exc:
        raise GeminiUnavailableError("Gemini returned a response that could not be read as valid JSON. Please retry.") from exc


# Backward-compatible helper for older project modules/tests.
def describe_scene_with_gemini(
    image: Image.Image,
    detections: list[dict[str, Any]] | None = None,
    api_key: str = "",
    model: str | None = None,
    timeout: float = 45.0,
) -> str:
    result = analyze_image_with_gemini(
        image=image,
        task="describe_objects",
        api_key=api_key,
        model=model,
        timeout=timeout,
    )
    return result["spoken_response"]
