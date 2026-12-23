"""Extract a spaced sample of the numbered ASL Alphabet photos."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import cv2
import mediapipe as mp
import numpy as np
from .alphabet import CACHE, LETTERS

BASE = Path.home() / "Downloads/archive (1)"


def extract(letter):
    output = CACHE / f"{letter}.npz"
    if output.exists():
        return
    start = time.perf_counter()
    train = BASE / "asl_alphabet_train/asl_alphabet_train" / letter
    test = BASE / "asl_alphabet_test/asl_alphabet_test" / f"{letter}_test.jpg"
    ids, rows = [], []
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1,
            model_complexity=0, min_detection_confidence=.45) as hands:
        for i in range(0, 3001, 5):
            path = train / f"{letter}{i}.jpg" if i else test
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(str(path))
            result = hands.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            if result.multi_hand_landmarks:
                points = np.array([[p.x, p.y, p.z] for p in result.multi_hand_landmarks[0].landmark])
                if np.isfinite(points).all() and np.ptp(points[:, 0]) > .01:
                    rows.append(points)
                    ids.append(i)
    tmp = output.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, points=np.asarray(rows, dtype=np.float32))
    tmp.replace(output)
    print(letter, len(ids), "test", 0 in ids, round(time.perf_counter()-start,1), flush=True)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=5) as pool:
        list(pool.map(extract, LETTERS))
