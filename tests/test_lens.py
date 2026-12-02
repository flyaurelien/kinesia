"""The focal-length estimators a run can pick."""

import tempfile
import unittest
from pathlib import Path

from kinesia.inference import lens
from kinesia.settings import FOCAL_MODELS, model_files


class FocalModelTests(unittest.TestCase):
    def test_every_choice_has_a_loader_and_a_weights_file(self):
        self.assertEqual(set(lens.MODELS), set(FOCAL_MODELS))
        self.assertTrue(set(FOCAL_MODELS.values()) <= set(model_files()))

    def test_anycalib_is_the_default(self):
        self.assertEqual(lens.DEFAULT_MODEL, "anycalib")

    def test_an_unknown_model_is_refused(self):
        with self.assertRaises(ValueError):
            lens.estimate_focal(Path("video.mp4"), 10, 640, 480, None, "cpu", "fisheye")

    def test_without_weights_the_image_diagonal_is_used(self):
        with tempfile.TemporaryDirectory() as folder:
            missing = Path(folder) / "model.pt"
            for name in FOCAL_MODELS:
                focal, source, samples = lens.estimate_focal(Path("video.mp4"), 10, 640, 480, missing, "cpu", name)
                self.assertEqual((focal, source, samples), (800.0, "default", []))


if __name__ == "__main__":
    unittest.main()
