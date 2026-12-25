# Changelog

## 0.6.0
- Changed Find an object, Describe detected objects and Read text to use Gemini image analysis.
- Added JSON-constrained output, local schema validation and a visible JSON result panel.
- Added in-session API-key entry and retained support for local Streamlit secrets/environment variables.
- Kept browser/device speech output, camera/upload inputs, preferences and image-quality checks.
- Removed Ultralytics/PyTorch from clean-install requirements; the legacy YOLO code remains in the repository but is not called by this app.
- Updated setup instructions, privacy disclosure and demo script for the Gemini-powered workflow.

## 0.5.0
- Preserved local YOLO object detection and local OCR as the core workflows.
- Added an opt-in Gemini scene-description feature.
