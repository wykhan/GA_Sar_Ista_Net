import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sar_ista_net.metrics import image_quality, reference_structure_metrics


class ImageQualityTests(unittest.TestCase):
    def test_uniform_and_single_scatterer_limits(self):
        uniform = image_quality(np.ones((4, 8), dtype=np.complex64))
        self.assertAlmostEqual(uniform["entropy_nats"], math.log(32))
        self.assertAlmostEqual(uniform["normalized_entropy"], 1.0)
        self.assertAlmostEqual(uniform["intensity_contrast"], 0.0)
        point = np.zeros((4, 8), complex)
        point[1, 2] = 2 - 3j
        result = image_quality(point)
        self.assertAlmostEqual(result["entropy_nats"], 0.0)
        self.assertAlmostEqual(result["intensity_contrast"], math.sqrt(31))
        self.assertAlmostEqual(result["effective_pixels"], 1.0)
        self.assertAlmostEqual(result["top_1pct_energy_fraction"], 1.0)

    def test_invariant_to_scale_phase_and_pixel_order(self):
        rng = np.random.default_rng(17)
        image = rng.standard_normal((10, 12)) + 1j * rng.standard_normal((10, 12))
        original = image_quality(image)
        transformed = image_quality(image * (1e80 * np.exp(0.7j)))
        reordered = image_quality(image.ravel()[::-1].reshape(image.shape))
        for key in original:
            self.assertAlmostEqual(original[key], transformed[key], places=11)
            self.assertAlmostEqual(original[key], reordered[key], places=11)
        intensity = np.abs(image) ** 2
        self.assertAlmostEqual(
            original["intensity_contrast"], float(intensity.std() / intensity.mean()), places=12
        )

    def test_zero_and_nonfinite_images_are_rejected(self):
        for value in [np.zeros((3, 3)), np.full((3, 3), np.nan), np.full((3, 3), np.inf)]:
            with self.assertRaises(ValueError):
                image_quality(value)

    def test_reference_metrics_preserve_energy_changes(self):
        reference = np.array([[1 + 2j, 2 - 3j], [0, 4j]])
        result = reference_structure_metrics(reference * 2, reference)
        self.assertAlmostEqual(result["magnitude_cosine_to_rma_proxy"], 1.0)
        self.assertAlmostEqual(result["energy_ratio_to_rma"], 4.0)


if __name__ == "__main__":
    unittest.main()
