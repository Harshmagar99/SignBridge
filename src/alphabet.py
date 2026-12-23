import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from .core import DATA, normalize, shape_features

CACHE = DATA / "alphabet"
LETTERS = "ABCDEFGHIKLMNOPQRSTUVWXY"


def archive_parts(folder=CACHE):
    """ID 0 is the supplied test image. Keep numbered blocks together."""
    parts = {name: ([], []) for name in ("train", "validation", "test", "supplied")}
    for label in LETTERS:
        with np.load(folder / f"{label}.npz") as data:
            ids = data["ids"]
            points = normalize(data["points"])
        masks = ((ids > 0) & (ids <= 2100), (ids > 2100) & (ids <= 2550),
                 ids > 2550, ids == 0)
        for (rows, labels), mask in zip(parts.values(), masks):
            rows.append(points[mask])
            labels.extend([label] * int(mask.sum()))
    return {k: (np.vstack(rows), np.array(labels, dtype=str))
            for k, (rows, labels) in parts.items()}


def mirror(x, y):
    flipped = x.copy()
    flipped[:, ::3] *= -1
    return np.vstack([x, flipped]), np.tile(y, 2)


def forest(geometry):
    trees = ExtraTreesClassifier(n_estimators=120, random_state=42,
                                 class_weight="balanced", n_jobs=4)
    if geometry:
        return Pipeline([("geometry", FunctionTransformer(shape_features)), ("trees", trees)])
    return trees
