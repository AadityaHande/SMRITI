import base64
import json
import unittest
from unittest.mock import patch

from PIL import Image

from assistant.gemini import (
    DEFAULT_GEMINI_MODEL,
    GeminiUnavailableError,
    analyze_image_with_gemini,
)


class GeminiImageAnalysisTests(unittest.TestCase):
    def _fake_response(self, result):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return json.dumps({
                    "candidates": [{
                        "content": {"parts": [{"text": json.dumps(result)}]}
                    }]
                }).encode("utf-8")
        return FakeResponse()

    def test_missing_key_does_not_call_network(self):
        with patch("assistant.gemini.urlopen") as network:
            with self.assertRaises(GeminiUnavailableError):
                analyze_image_with_gemini(Image.new("RGB", (40, 30)), "describe_objects", "")
            network.assert_not_called()

    def test_find_object_returns_validated_json(self):
        payload = {
            "status": "found",
            "target": "Water bottle",
            "objects": [{
                "name": "water bottle",
                "position": "centre",
                "description": "A clear bottle with a blue cap",
            }],
            "visible_text": "",
            "spoken_response": "A water bottle is visible near the centre.",
        }
        with patch("assistant.gemini.urlopen", return_value=self._fake_response(payload)) as network:
            result = analyze_image_with_gemini(
                Image.new("RGB", (80, 60), "white"),
                "find_object",
                "test-key",
                target="Water bottle",
            )

        self.assertEqual(result["status"], "found")
        self.assertEqual(result["objects"][0]["position"], "centre")
        self.assertIn("water bottle", result["spoken_response"].lower())
        request = network.call_args.args[0]
        self.assertIn(f"{DEFAULT_GEMINI_MODEL}:generateContent", request.full_url)
        self.assertEqual(request.get_header("X-goog-api-key"), "test-key")
        sent = json.loads(request.data.decode("utf-8"))
        self.assertEqual(sent["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("responseJsonSchema", sent["generationConfig"])
        image_data = sent["contents"][0]["parts"][1]["inline_data"]["data"]
        self.assertTrue(base64.b64decode(image_data))

    def test_read_text_returns_text_for_speech(self):
        payload = {
            "status": "ok",
            "target": "",
            "objects": [],
            "visible_text": "WELCOME TO MITAOE",
            "spoken_response": "The visible text reads: WELCOME TO MITAOE.",
        }
        with patch("assistant.gemini.urlopen", return_value=self._fake_response(payload)):
            result = analyze_image_with_gemini(
                Image.new("RGB", (80, 60), "white"), "read_text", "test-key"
            )
        self.assertEqual(result["visible_text"], "WELCOME TO MITAOE")
        self.assertIn("WELCOME TO MITAOE", result["spoken_response"])

    def test_found_without_matching_target_is_downgraded_to_uncertain(self):
        payload = {
            "status": "found",
            "target": "Water bottle",
            "objects": [{"name": "cup", "position": "left", "description": "A cup"}],
            "visible_text": "",
            "spoken_response": "A water bottle is visible.",
        }
        with patch("assistant.gemini.urlopen", return_value=self._fake_response(payload)):
            result = analyze_image_with_gemini(
                Image.new("RGB", (80, 60), "white"),
                "find_object",
                "test-key",
                target="Water bottle",
            )
        self.assertEqual(result["status"], "uncertain")

    def test_malformed_json_is_rejected(self):
        class FakeResponse:
            def __enter__(self): return self
            def __exit__(self, *_args): return False
            def read(self):
                return json.dumps({"candidates": [{"content": {"parts": [{"text": "not json"}]}}]}).encode()
        with patch("assistant.gemini.urlopen", return_value=FakeResponse()):
            with self.assertRaises(GeminiUnavailableError):
                analyze_image_with_gemini(
                    Image.new("RGB", (80, 60)), "describe_objects", "test-key"
                )


if __name__ == "__main__":
    unittest.main()
