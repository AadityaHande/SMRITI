"""SMRITI — Gemini-powered Smart Visual Assistance demo."""

from __future__ import annotations

import html
import io
import json
from typing import Any

import streamlit as st
from PIL import Image, ImageOps

from assistant.gemini import (
    GeminiUnavailableError,
    analyze_image_with_gemini,
    get_api_key,
    get_model_name,
)
from audio.speech_output import render_speech_player
from vision.detector import SUPPORTED_TARGETS
from vision.image_quality import assess_image


st.set_page_config(
    page_title="SMRITI | Smart Visual Assistance",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { max-width: 1120px; padding-top: 1.7rem; padding-bottom: 2.5rem; }
      h1, h2, h3 { letter-spacing: -0.02em; }
      div.stButton > button { min-height: 2.9rem; font-weight: 600; }
      div[data-testid="stRadio"] label p { font-size: 1rem; }
      .smriti-subtitle { color: #a8b2c1; font-size: 1.02rem; line-height: 1.55; }
      .smriti-small { color: #9aa5b4; font-size: .88rem; }
      .smriti-result { padding: 1rem 1.1rem; border-radius: .75rem;
        border: 1px solid rgba(120, 140, 160, .24); }
    </style>
    """,
    unsafe_allow_html=True,
)


def decode_image(raw_bytes: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(raw_bytes))
    return ImageOps.exif_transpose(image).convert("RGB")


def queue_speech(action: str, text: str = "") -> None:
    event_id = int(st.session_state.get("speech_event_id", 0)) + 1
    st.session_state["speech_event_id"] = event_id
    st.session_state["speech_event"] = {
        "event_id": event_id,
        "action": action,
        "text": text,
    }


def init_state() -> None:
    defaults = {
        "last_result": None,
        "speech_event_id": 0,
        "speech_event": {"event_id": 0, "action": "none", "text": ""},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()

# Header
st.markdown("<div class='smriti-small'>SMART VISUAL ASSISTANCE</div>", unsafe_allow_html=True)
st.title("SMRITI")
st.markdown(
    "<div class='smriti-subtitle'>Get visual information through clear spoken assistance.</div>",
    unsafe_allow_html=True,
)
st.write(
    "SMRITI can identify visible objects, read printed text and describe a scene "
    "through an audio-first interaction."
)

with st.sidebar:
    st.header("Preferences")
    speech_language = st.selectbox("Spoken language", ["English (India)", "English (United States)"])
    speech_rate = st.slider("Speech speed", min_value=0.7, max_value=1.2, value=0.95, step=0.05)
    language_code = "en-IN" if speech_language == "English (India)" else "en-US"
    st.checkbox("Show image analysis", value=True, key="show_image_analysis")

    st.divider()
    st.subheader("Gemini connection")
    configured_key = get_api_key()
    entered_key = st.text_input(
        "Gemini API key",
        type="password",
        placeholder="Paste your Google AI Studio key",
        help="Alternatively, configure GEMINI_API_KEY in .streamlit/secrets.toml.",
        key="gemini_key_input",
    )
    gemini_api_key = entered_key.strip() or configured_key
    try:
        gemini_model = get_model_name()
    except GeminiUnavailableError as exc:
        gemini_model = "gemini-3.5-flash-lite"
        st.error(str(exc))

    if gemini_api_key:
        st.success("API key detected")
    else:
        st.warning("Add your Gemini API key to enable image analysis.")
    st.caption(f"Model: `{gemini_model}`")
    st.caption("Images are sent to Google Gemini when you analyse them. SMRITI does not save uploaded images to a project data store. Review Google's API data-use terms before use.")
    st.divider()
    st.caption("The API key entered here is kept in this Streamlit session. For repeated use, configure the local secrets file.")

st.subheader("What would you like help with?")
task = st.radio(
    "Select an assistance task",
    ["Find an object", "Describe detected objects", "Read text"],
    horizontal=True,
    label_visibility="collapsed",
    key="task_choice",
)

selected_target: str | None = None
if task == "Find an object":
    target_name = st.selectbox("Choose the object", list(SUPPORTED_TARGETS.keys()))
    selected_target = target_name

st.divider()
left, right = st.columns([1.15, 0.85], gap="large")
with left:
    st.subheader("Capture an image")
    image_source = st.radio(
        "Image source",
        ["Camera", "Upload image"],
        horizontal=True,
        label_visibility="collapsed",
    )
    raw_image: bytes | None = None
    if image_source == "Camera":
        capture = st.camera_input("Take a picture")
        if capture is not None:
            raw_image = capture.getvalue()
    else:
        upload = st.file_uploader("Choose a picture", type=["jpg", "jpeg", "png", "webp"])
        if upload is not None:
            raw_image = upload.getvalue()

with right:
    st.subheader("How to use SMRITI")
    st.markdown(
        "1. Select the help you need.\n"
        "2. Capture an image or upload a picture.\n"
        "3. Select **Analyse image**.\n"
        "4. SMRITI sends the image to Gemini and receives structured JSON.\n"
        "5. Listen to the spoken response."
    )
    st.markdown(
        "<div class='smriti-small'>For object finding, choose the item before capturing the image.</div>",
        unsafe_allow_html=True,
    )

image: Image.Image | None = None
quality = None
if raw_image:
    try:
        image = decode_image(raw_image)
        quality = assess_image(image)
    except Exception:
        st.error("This image could not be opened. Please use a JPG, PNG or WEBP image.")

if image is not None and quality is not None:
    if st.session_state["show_image_analysis"]:
        st.image(image, caption="Captured image", use_container_width=True)

    for warning in quality.warnings:
        st.warning(warning)
    for warning in quality.blocking_warnings:
        st.error(warning)

    analyse = st.button(
        "Analyse image with Gemini",
        type="primary",
        use_container_width=True,
        disabled=bool(quality.blocking_warnings),
    )
    if analyse:
        if not gemini_api_key:
            st.error("Gemini API key is missing. Add it in Preferences and analyse the image again.")
        else:
            task_code = {
                "Find an object": "find_object",
                "Describe detected objects": "describe_objects",
                "Read text": "read_text",
            }[task]
            with st.spinner("SMRITI is analysing the image with Gemini..."):
                try:
                    analysis = analyze_image_with_gemini(
                        image=image,
                        task=task_code,
                        target=selected_target,
                        api_key=gemini_api_key,
                        model=gemini_model,
                    )
                    result = {
                        "task": task,
                        "response": analysis["spoken_response"],
                        "status": analysis["status"],
                        "objects": analysis["objects"],
                        "visible_text": analysis["visible_text"],
                        "target": analysis["target"],
                        "json": analysis,
                        "response_source": f"Google Gemini · {gemini_model}",
                        "quality_warnings": list(quality.warnings),
                    }
                    st.session_state["last_result"] = result
                    queue_speech("speak", result["response"])
                except GeminiUnavailableError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"SMRITI could not complete this request: {exc}")

last = st.session_state.get("last_result")
if last:
    st.divider()
    st.subheader("SMRITI response")
    if last.get("status") in {"found", "ok"}:
        st.success(last["response"])
    else:
        st.warning(last["response"])
    st.caption(f"Response source: {last.get('response_source', 'Gemini')}")

    response_col, pause_col, resume_col, stop_col = st.columns([1.4, 1, 1, 1])
    with response_col:
        if st.button("Hear response", type="primary", use_container_width=True):
            queue_speech("speak", last["response"])
    with pause_col:
        if st.button("Pause", use_container_width=True):
            queue_speech("pause")
    with resume_col:
        if st.button("Resume", use_container_width=True):
            queue_speech("resume")
    with stop_col:
        if st.button("Stop", use_container_width=True):
            queue_speech("stop")

    if last.get("quality_warnings"):
        st.caption("The image had some quality limitations. A clearer capture may improve the result.")

    if last["task"] in {"Find an object", "Describe detected objects"}:
        st.subheader("Objects identified by Gemini")
        if last.get("objects"):
            st.dataframe(
                [
                    {
                        "Object": item["name"],
                        "Image position": item["position"].capitalize(),
                        "Description": item["description"],
                    }
                    for item in last["objects"]
                ],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.write("No objects were confidently identified in this image.")

    if last["task"] == "Read text":
        st.subheader("Text identified by Gemini")
        if last.get("visible_text"):
            st.text_area("Recognised text", value=last["visible_text"], height=150, disabled=True)
        else:
            st.write("No readable text was confidently identified.")

    with st.expander("View Gemini JSON response"):
        st.json(last.get("json", {}))

with st.expander("About SMRITI"):
    st.write(
        "SMRITI is designed to provide additional visual information through audio. "
        "Object positions are approximate locations within the captured image, not physical directions or distances."
    )
    st.write(
        "Gemini can make mistakes or miss objects. Please continue using established mobility aids and practices. "
        "SMRITI does not provide road-crossing instructions or guarantee a safe route."
    )

st.caption("SMRITI · Smart Visual Assistance")

event = st.session_state["speech_event"]
render_speech_player(
    event_id=event["event_id"],
    action=event["action"],
    text=event.get("text", ""),
    language=language_code,
    rate=speech_rate,
)
