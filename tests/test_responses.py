import unittest

from assistant.responses import object_response
from vision.detector import Detection


class ResponseTests(unittest.TestCase):
    def test_target_not_found_is_uncertain_not_absent(self):
        response = object_response([], "bottle")
        self.assertIn("could not identify", response)
        self.assertIn("cannot confirm", response)

    def test_detected_target_uses_image_relative_direction(self):
        item = Detection("bottle", 0.9, 10, 10, 100, 100, 55, 55, "left")
        response = object_response([item], "bottle")
        self.assertIn("left side of the image", response)


if __name__ == "__main__":
    unittest.main()
