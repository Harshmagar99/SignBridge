import unittest
import numpy as np
from src.core import normalize, Gate
from src.train_lstm import split


class TestSigns(unittest.TestCase):
    def test_normalize(self):
        points = np.arange(63).reshape(21, 3)
        np.testing.assert_allclose(normalize(points), normalize(points*3 + 9))
        with self.assertRaises(ValueError):
            normalize(np.zeros(63))
        clip = np.stack([points, points+4])
        self.assertGreater(normalize(clip, True)[1, 0], 0)

    def test_repeat(self):
        gate = Gate()
        tokens = []
        for i, label in enumerate(["L"]*24 + [None]*5 + ["L"]*12 + ["O"]*12):
            token = gate.update(label, .95, i/10)
            if token:
                tokens.append(token)
        self.assertEqual(tokens, list("LLO"))

    def test_filter(self):
        gate = Gate()
        for i in range(30):
            self.assertIsNone(gate.update("UNKNOWN", 1, i))
            self.assertIsNone(gate.update("A", .8, i+.5))

    def test_participants(self):
        people = np.repeat(np.arange(8), 2)
        parts = split(np.tile([0,1], 8), people)
        self.assertEqual(sum(len(set(people[i])) for i in parts), 8)
        with self.assertRaises(ValueError):
            split(np.array([0,1]), ["P", "P"])
