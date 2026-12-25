# SMRITI Demo Script — Gemini Build

## Before the demonstration

- Run `setup_windows.bat` once.
- Add a valid Gemini API key in Preferences or `.streamlit/secrets.toml`.
- Start the website with `run_smriti.bat` and open `http://localhost:8501`.
- Keep three test images ready: a clear water bottle, a scene with several common objects, and a printed page/sign.

## Demonstration flow

1. Select **Find an object**, choose **Water bottle**, and capture/upload the bottle image.
2. Select **Analyse image with Gemini**. Show the result status, spoken response and object table.
3. Expand **View Gemini JSON response** to show the structured output.
4. Select **Describe detected objects** and analyse the multi-object scene. Explain that left/centre/right are image-relative estimates.
5. Select **Read text** and analyse the printed page. Show the extracted text and play the spoken response.
6. Demonstrate Hear, Pause, Resume and Stop.

## Technical explanation

The Streamlit interface sends the selected image and task prompt from the Python server to Gemini. Gemini returns a JSON object containing the result status, objects, image-relative positions, visible text and a short spoken response. SMRITI validates the JSON fields, displays the result and passes the spoken response to browser/device text-to-speech.

This demonstration build uses Gemini for image understanding. It does not run the local YOLO detector, so it avoids the earlier PyTorch/Windows DLL loading issue. Internet access and a working Gemini API key are required.

## Limitations

Gemini may miss or misidentify objects. Image-relative positions are approximate and do not measure physical distance. The prototype is not a navigation or collision-avoidance system and must not be used to determine whether a path or road is safe.
