# SMRITI — Gemini-Powered Smart Visual Assistance

**Version: 0.6.0**

SMRITI is an audio-first visual assistance prototype for blind and low-vision users. This review build uses the Gemini API as the primary image-understanding engine. It accepts a camera capture or uploaded image, requests structured JSON from Gemini, validates the result, and reads the spoken response through the browser/device speech engine.

## Demo features

- **Find an object:** choose an everyday object and ask Gemini whether it is visible.
- **Describe detected objects:** identify visible objects and estimate their left/centre/right position within the image.
- **Read text:** extract visible text and read it aloud.
- **Structured output:** inspect the JSON returned by Gemini in the result panel.
- **Audio controls:** hear, pause, resume and stop the spoken response.
- **Image-quality checks:** warn about very small, dark, bright or blurry captures.

This build does not call YOLO for its primary workflows. The older YOLO implementation remains in `vision/detector.py` for reference, but Ultralytics/PyTorch are no longer required to install or run this Gemini demo. Gemini requires an internet connection and a valid API key.

## Windows setup

Requirements: Python 3.11 or 3.12.

1. Extract this ZIP into a normal writable folder.
2. Run `setup_windows.bat` once.
3. Add your Gemini API key using one of the options below.
4. Run `run_smriti.bat`.
5. Open `http://localhost:8501` in Chrome or Edge.

The new requirements intentionally omit Ultralytics and PyTorch. This avoids the local model/DLL loading problem and makes the clean installation smaller. Existing installed packages in an older `.venv` do not need to be removed.

## Add your Gemini API key

**Quick method:** paste the key into the password field under **Preferences → Gemini connection**. It stays in the current Streamlit session and is not written into the project files.

**Persistent local method:**

1. Create an API key in [Google AI Studio](https://aistudio.google.com/apikey).
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml`.
3. Replace `paste-your-key-here` with your API key.
4. Restart SMRITI.

The `.streamlit/secrets.toml` file is excluded by `.gitignore`. Never commit or share it. The key is sent from the Python server to Google's Gemini API; it is not embedded in browser JavaScript.

## Gemini model selection

Default: `gemini-3.5-flash-lite`, selected for lower latency and cost-sensitive workloads. To use a stronger model, change `GEMINI_MODEL` in `.streamlit/secrets.toml` to `gemini-3.8-flash`. Model availability, quotas and pricing depend on the Google AI Studio project and can change.

## Image and privacy behaviour

When **Analyse image with Gemini** is selected, the image is sent to Google's Gemini API for processing. SMRITI does not write the captured image to a project data store, but the request is processed by Google under the terms and settings of the API project. Do not upload sensitive images unless the user has permission and understands this data flow.

The API response is requested as JSON and then checked by SMRITI before it is displayed or spoken. JSON formatting does not guarantee that the visual interpretation is correct. Always verify results in controlled tests.

## Demonstration flow

1. Add a valid Gemini API key in Preferences.
2. Select **Find an object**, choose **Water bottle**, and upload/capture a clear bottle image.
3. Select **Analyse image with Gemini**.
4. Show the detected object, approximate image position, JSON response and spoken result.
5. Select **Describe detected objects** and analyse a scene with several everyday objects.
6. Select **Read text** and upload a clear image of a printed page or sign.
7. Use **Hear response**, **Pause**, **Resume** and **Stop** to demonstrate speech controls.

For a reliable presentation, use well-lit images with one clear target object, then test a multi-object scene and a printed page. Keep a second image ready in case network access or API quota is unavailable.

## Troubleshooting

- **API key missing:** enter the key in Preferences or configure `.streamlit/secrets.toml`, then rerun the analysis.
- **401/403:** check that the key is valid and its API project has Gemini API access.
- **404/model not found:** check the `GEMINI_MODEL` spelling and whether the model is available to your project.
- **429:** the API project's quota or rate limit has been reached.
- **Image too blurry/dark:** recapture with more light, hold the camera steady and keep the target visible.
- **Network error:** check internet access; this Gemini-powered demo does not provide offline image understanding.

## Safety and limitations

Image positions (left, centre, right) are approximate positions within the captured image. They are not physical directions or distance measurements. Gemini can miss objects or produce incorrect descriptions. SMRITI does not provide collision avoidance, road-crossing instructions or a guarantee that a walking path is clear. It supplements, and does not replace, established mobility aids and practices.

## Tests

With the project environment active:

```cmd
python -m pytest -q
```

The tests mock the API response to verify JSON validation and request construction. They do not test live API access or establish real-world recognition accuracy.
