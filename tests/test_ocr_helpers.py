import unittest

from vision.ocr import _mean_confidence
from assistant.responses import ocr_response


class OCRHelperTests(unittest.TestCase):
    def test_mean_confidence_ignores_invalid_tokens(self):
        self.assertAlmostEqual(_mean_confidence([80, 60, -1]), 70.0)

    def test_mean_confidence_returns_none_when_no_words(self):
        self.assertIsNone(_mean_confidence([-1, -1]))

    def test_low_confidence_requests_recapture(self):
        result = ocr_response("M8in Street", 30)
        self.assertIn("not clear enough", result)
        self.assertNotIn("M8in Street", result)

    def test_medium_confidence_warns_user(self):
        result = ocr_response("Main Street", 55)
        self.assertIn("may not have read every word", result)

    def test_high_confidence_reads_text(self):
        result = ocr_response("Main Street", 90)
        self.assertEqual(result, "The visible text reads: Main Street")


if __name__ == "__main__":
    unittest.main()
