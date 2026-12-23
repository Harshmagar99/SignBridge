import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.alphabet import LETTERS, archive_parts, mirror, forest
from src.core import shape_features, probabilities


class TestAlphabet(unittest.TestCase):
    def test_partitions(self):
        ids = np.array([0, 5, 2100, 2105, 2550, 2555, 3000])
        points = np.random.default_rng(0).random((len(ids), 21, 3))
        with tempfile.TemporaryDirectory() as directory:
            for letter in LETTERS:
                np.savez(Path(directory) / f"{letter}.npz", ids=ids, points=points)
            parts = archive_parts(Path(directory))
        self.assertEqual(len(LETTERS), 24)
        self.assertFalse(set("JZ") & set(LETTERS))
        for name, (x, y) in parts.items():
            self.assertEqual(set(y), set(LETTERS))
            self.assertEqual(x.shape, (24 if name == "supplied" else 48, 63))
        unique = np.unique(np.vstack([x for x, _ in parts.values()]), axis=0)
        self.assertEqual(len(unique), len(ids))

    def test_distance_invariance_and_live_predictions(self):
        x = np.random.default_rng(2).random((16, 63))
        y = np.repeat(["A", "B"], 8)
        rows, labels = mirror(x, y)
        distances = shape_features(rows)[:, 63:]
        np.testing.assert_allclose(distances[:16], distances[16:])
        np.testing.assert_array_equal(labels[:16], labels[16:])
        model = forest(True).set_params(trees__n_estimators=5).fit(rows, labels)
        np.testing.assert_allclose(probabilities(model, rows[:1]), model.predict_proba(rows[:1])[0])
