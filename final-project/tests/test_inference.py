import unittest
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from inference import (
    extract_color_texture_features,
    load_rtrees_model,
    positive_vote_fraction,
    predict_rtrees_mask,
)


def make_test_model():
    features = np.vstack(
        [
            np.zeros((32, 9), dtype=np.float32),
            np.full((32, 9), 255, dtype=np.float32),
        ]
    )
    labels = np.concatenate(
        [np.zeros(32, dtype=np.int32), np.ones(32, dtype=np.int32)]
    )
    model = cv2.ml.RTrees_create()
    model.setMaxDepth(5)
    model.setMinSampleCount(1)
    model.setTermCriteria((cv2.TERM_CRITERIA_MAX_ITER, 20, 0))
    if not model.train(features, cv2.ml.ROW_SAMPLE, labels):
        raise RuntimeError("Could not train the synthetic RTrees test model.")
    return model


class InferenceTests(unittest.TestCase):
    def test_feature_rows_match_full_image_features(self):
        image = np.random.default_rng(42).integers(
            0, 256, size=(25, 32, 3), dtype=np.uint8
        )
        full = extract_color_texture_features(image)
        tiled = np.concatenate(
            [
                extract_color_texture_features(image, start, min(start + 7, 25))
                for start in range(0, 25, 7)
            ],
            axis=0,
        )
        np.testing.assert_allclose(tiled, full, rtol=0, atol=1e-4)
        self.assertEqual(full.shape, (25, 32, 9))

    def test_vote_probabilities_and_mask_dimensions(self):
        model = make_test_model()
        features = np.vstack(
            [
                np.zeros((4, 9), dtype=np.float32),
                np.full((4, 9), 255, dtype=np.float32),
            ]
        )
        probabilities = positive_vote_fraction(model, features)
        self.assertEqual(probabilities.shape, (8,))
        self.assertTrue(np.all((probabilities >= 0) & (probabilities <= 1)))

        image = np.zeros((18, 30, 3), dtype=np.uint8)
        _, mask = predict_rtrees_mask(
            model, image, threshold=0.5, target_size=(15, 9)
        )
        self.assertEqual(mask.shape, (9, 15))

    def test_saved_rtrees_artifact_can_be_loaded(self):
        import tempfile
        from pathlib import Path

        model = make_test_model()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.xml"
            model.save(str(path))
            loaded = load_rtrees_model(path)
            self.assertTrue(loaded.isTrained())
            self.assertEqual(loaded.getVarCount(), 9)


if __name__ == "__main__":
    unittest.main()
