import unittest

from vision.direction import direction_phrase, image_sector


class DirectionTests(unittest.TestCase):
    def test_left_third(self):
        self.assertEqual(image_sector(100, 900), "left")

    def test_centre_third(self):
        self.assertEqual(image_sector(450, 900), "centre")

    def test_right_third(self):
        self.assertEqual(image_sector(800, 900), "right")

    def test_direction_phrase(self):
        self.assertEqual(direction_phrase("left"), "near the left side of the image")

    def test_invalid_width(self):
        with self.assertRaises(ValueError):
            image_sector(10, 0)


if __name__ == "__main__":
    unittest.main()
