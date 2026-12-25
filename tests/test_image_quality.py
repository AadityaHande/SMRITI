import unittest

import numpy as np
from PIL import Image

from vision.image_quality import assess_image


class ImageQualityTests(unittest.TestCase):
    def test_normal_image_is_not_blocked(self):
        rng = np.random.default_rng(42)
        pixels = rng.integers(0, 256, size=(300, 400, 3), dtype=np.uint8)
        report = assess_image(Image.fromarray(pixels, mode="RGB"))
        self.assertEqual(report.blocking_warnings, ())

    def test_tiny_image_is_blocked(self):
        image = Image.new("RGB", (80, 60), "white")
        report = assess_image(image)
        self.assertTrue(any("too small" in note for note in report.blocking_warnings))

    def test_extremely_dark_image_is_blocked(self):
        image = Image.new("RGB", (640, 480), (0, 0, 0))
        report = assess_image(image)
        self.assertTrue(any("too dark" in note for note in report.blocking_warnings))


if __name__ == "__main__":
    unittest.main()
