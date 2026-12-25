import unittest
import numpy as np
from PIL import Image

from vision.detector import run_detection


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeBoxes:
    def __init__(self):
        self.xyxy = FakeTensor([[10, 10, 90, 90], [205, 10, 285, 90]])
        self.conf = FakeTensor([0.91, 0.82])
        self.cls = FakeTensor([39, 39])  # COCO bottle class

    def __len__(self):
        return 2


class FakeResult:
    boxes = FakeBoxes()
    names = {39: "bottle"}


class FakeModel:
    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        return [FakeResult()]


class DetectorAdapterTests(unittest.TestCase):
    def test_maps_detected_boxes_to_image_sectors(self):
        model = FakeModel()
        image = Image.new("RGB", (300, 100), "white")
        results = run_detection(image, model, confidence_threshold=0.35)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].direction, "left")
        self.assertEqual(results[1].direction, "right")
        self.assertEqual(results[0].label, "bottle")

    def test_applies_target_filter(self):
        model = FakeModel()
        image = Image.new("RGB", (300, 100), "white")
        results = run_detection(image, model, target_label="chair")
        self.assertEqual(results, [])

    def test_passes_confidence_threshold_to_model(self):
        model = FakeModel()
        image = Image.new("RGB", (300, 100), "white")
        run_detection(image, model, confidence_threshold=0.65)
        self.assertEqual(model.last_kwargs["conf"], 0.65)

    def test_passes_inference_device_and_image_size(self):
        model = FakeModel()
        image = Image.new("RGB", (300, 100), "white")
        run_detection(image, model, device="cpu", image_size=416)
        self.assertEqual(model.last_kwargs["device"], "cpu")
        self.assertEqual(model.last_kwargs["imgsz"], 416)


if __name__ == "__main__":
    unittest.main()
