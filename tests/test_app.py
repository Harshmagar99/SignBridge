import unittest
from unittest.mock import patch
import joblib
import numpy as np
from streamlit.testing.v1 import AppTest
from src.core import MODEL, probabilities
from src.train_model import starter


class TestApp(unittest.TestCase):
    def test_pages_and_sign(self):
        app = AppTest.from_file("app.py", default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.radio(key="page").value, "Live recognition")
        self.assertTrue(any("Camera preview" in block.value for block in app.markdown))
        for page in ["Home","About","Learn","Record signs","Model performance","Live recognition"]:
            app.radio(key="page").set_value(page).run()
            self.assertFalse(app.exception)
        model, _ = joblib.load(MODEL)
        x, y = starter("test")
        probs = model.predict_proba(x)
        for i in range(10):
            np.testing.assert_allclose(probabilities(model, x[i:i+1]), probs[i])
        index = np.where((model.classes_[probs.argmax(1)] == y) & (probs.max(1) >= .85))[0][0]

        def stream(_):
            for _ in range(12):
                yield np.zeros((32,32,3), dtype=np.uint8), x[index].reshape(21,3), 0

        with patch("src.camera.frames", stream):
            app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.metric[0].label, "Detected sign")
        self.assertTrue(app.get("image")[0].value[0].startswith("data:image/jpeg;base64,"))
        self.assertEqual(app.metric[0].value, y[index])
        self.assertEqual([b.label for b in app.button], ["Stop camera"])
        app.button[0].click().run()
        self.assertFalse(app.metric)
        self.assertFalse(app.get("image"))

    def test_detector(self):
        from src.camera import mp
        with mp.solutions.hands.Hands(model_complexity=0) as tracker:
            self.assertFalse(tracker.process(np.zeros((240,320,3), np.uint8)).multi_hand_landmarks)
