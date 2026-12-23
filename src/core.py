from collections import Counter, deque
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset"
MODEL = ROOT / "models" / "sign_model.pkl"
CSV = DATA / "landmarks.csv"
COLUMNS = [f"{axis}{i}" for i in range(1, 22) for axis in "xyz"]


def normalize(points, motion=False):
    p = np.asarray(points, dtype=float).reshape(-1, 21, 3)
    local = p - p[:, :1]
    scale = np.linalg.norm(local, axis=2).max(axis=1)
    if not np.isfinite(p).all() or np.any(scale < 1e-6):
        raise ValueError("Invalid hand coordinates")
    if motion:
        # Retain wrist travel across the clip, including the strokes of J and Z.
        return ((p - p[0, 0]) / np.median(scale)).reshape(-1, 63)
    return (local / scale[:, None, None]).reshape(-1, 63)


class Gate:
    def __init__(self):
        self.votes = deque(maxlen=10)
        self.last = self.candidate = self.absent = None

    def update(self, label, confidence, now, threshold=.85):
        if label is None:
            if self.absent is None:
                self.absent = now
            if now - self.absent >= .3:
                self.last = None
        else:
            self.absent = None
        vote = label if confidence >= threshold and label != "UNKNOWN" else None
        self.votes.append(vote)
        if vote != self.candidate:
            self.candidate, self.start = vote, now
        if (vote and vote != self.last and now - self.start >= .6
                and Counter(self.votes)[vote] >= 6):
            self.last = vote
            return vote


def shape_features(rows):
    """Add hand-size-normalized distances between joints and fingertips."""
    points = np.asarray(rows).reshape(-1, 21, 3)
    joints = points[:, [0, 3, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20]]
    a, b = np.triu_indices(joints.shape[1], k=1)
    distances = np.linalg.norm(joints[:, a] - joints[:, b], axis=2)
    return np.column_stack((rows, distances))


def probabilities(model, row):
    if hasattr(model, "named_steps") and "geometry" in model.named_steps:
        row = model.named_steps["geometry"].transform(row)
        model = model.named_steps["trees"]
    if hasattr(model, "estimators_"):
        # Validate once for all trees instead of once per estimator.
        sample = np.ascontiguousarray(row, dtype=np.float32)
        if sample.shape != (1, model.n_features_in_) or not np.isfinite(sample).all():
            raise ValueError("Expected one valid hand")
        return np.mean([tree.predict_proba(sample, check_input=False)[0]
                        for tree in model.estimators_], axis=0)
    return model.predict_proba(row)[0]
