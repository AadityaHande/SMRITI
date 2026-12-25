# SMRITI Project Overview — Gemini Demo Build

## Intended user

SMRITI is designed for people who are blind or have low vision and need selected visual information communicated through audio.

## Main functions in this demo build

### Object finding
The user selects an object and captures or uploads an image. The application sends the image and selected target to Gemini. Gemini returns a structured result indicating whether the target is visible or uncertain, plus an approximate horizontal position in the image.

### Scene information
Gemini identifies clearly visible objects in the captured image and returns a short spoken summary with approximate left, centre or right image positions.

### Text reading
The user captures a printed page, sign or label. Gemini extracts visible text and prepares it for speech output. Unclear text should be reported as uncertain instead of guessed.

## Processing sequence

1. The user selects an assistance task.
2. The camera captures an image or the user uploads one.
3. The application checks whether the image is suitable for processing.
4. The Python server sends the image and task prompt to the Gemini API.
5. Gemini returns JSON; the application validates the expected fields and prepares the response.
6. The response is displayed and spoken through browser/device text-to-speech.

## Software structure

- `app.py` — Streamlit interface, task handling, result display and speech controls.
- `assistant/gemini.py` — Gemini API request, JSON schema, parsing and validation.
- `vision/image_quality.py` — basic image-quality checks.
- `vision/detector.py` — retained legacy local YOLO code; not invoked by this demo app.
- `vision/ocr.py` — retained optional local Tesseract adapter; not invoked by this demo app.
- `audio/player/` — browser speech output controls.

## Current limitations

Gemini requires internet access and a valid API key. It may miss or misidentify objects and may make mistakes when reading text. Positions refer only to approximate regions within the captured image; they are not measurements of physical distance, safe walking directions or proof that a path is clear. The system does not provide road-crossing or collision-avoidance instructions.
