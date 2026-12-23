import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from .core import DATA, CSV, MODEL, COLUMNS, normalize, probabilities
from .alphabet import CACHE, LETTERS, archive_parts, forest, mirror


def starter(split):
    def load(name):
        return np.load(DATA / f"{name}.npy", allow_pickle=False)
    x = load("X_" + split) * load("std") + load("mean")
    ids = load("y_" + split)
    if set(ids) != set(range(26)):
        raise ValueError("Unexpected source labels")
    mask = ~np.isin(ids, [9, 25])
    return normalize(x[mask, :63]), np.array([chr(65 + i) for i in ids[mask]])


def combined(parts, output):
    x, y = starter("train")
    xa, xv, ya, yv = train_test_split(x, y, test_size=.18, stratify=y, random_state=42)
    ax, ay = parts["train"]
    vx, vy = parts["validation"]
    fit = mirror(np.vstack([xa, ax]), np.concatenate([ya, ay]))
    scores = {}
    for geometry in (False, True):
        candidate = forest(geometry).fit(*fit)
        score = np.mean([f1_score(truth, candidate.predict(rows), average="macro")
                         for rows, truth in [(xv, yv), (vx, vy)]])
        scores["Extra Trees + distances" if geometry else "Extra Trees"] = float(score)
        print(scores, flush=True)
    name = max(scores, key=scores.get)
    best = forest(name.endswith("distances"))
    x = np.vstack([x, ax, vx])
    y = np.concatenate([y, ay, vy])
    best.fit(*mirror(x, y))
    baseline = MODEL.with_name("starter.pkl")
    old = joblib.load(baseline)[0] if baseline.exists() else None
    benchmarks = {}
    tests = {"Starter": starter("test"), "Archive block": parts["test"],
             "Archive supplied": parts["supplied"]}
    for source, (rows, truth) in tests.items():
        if not len(rows):
            continue
        results = {"Detected": len(rows)}
        for key, model in [("Original", old), ("Combined", best)]:
            if model is not None:
                p = model.predict_proba(rows)
                results[key] = float(np.mean(model.classes_[p.argmax(1)] == truth))
                results[key + " coverage"] = float(np.mean(p.max(1) >= .85))
        benchmarks[source] = results
        print(source, results, flush=True)
    xt, yt = tests["Starter"]
    save(best, scores, name, x, y, xt, yt, output, benchmarks)


def train(output=MODEL):
    DATA.mkdir(exist_ok=True)
    if all((CACHE / f"{letter}.npz").exists() for letter in LETTERS):
        return combined(archive_parts(), output)
    x, y = starter("train")
    xt, yt = starter("test")
    xa, xv, ya, yv = train_test_split(x, y, test_size=.18, stratify=y, random_state=42)
    candidates = [
        RandomForestClassifier(n_estimators=140, random_state=42, class_weight="balanced"),
        KNeighborsClassifier(n_neighbors=5, weights="distance"),
    ]
    scores = {}
    for clf in candidates:
        pred = clf.fit(xa, ya).predict(xv)
        scores[type(clf).__name__] = f1_score(yv, pred, average="macro")
    best = candidates[np.argmax(list(scores.values()))]
    best.fit(x, y)
    save(best, scores, type(best).__name__, x, y, xt, yt, output)


def save(best, scores, name, x, y, xt, yt, output, benchmarks=None):
    probs = best.predict_proba(xt)
    pred = best.classes_[probs.argmax(1)]
    start = time.perf_counter()
    for row in xt[:100]:
        probabilities(best, row[None])
    report = dict(validation=scores, name=name, benchmarks=benchmarks,
                  latency=(time.perf_counter()-start)*10,
                  confidence=probs.max(1), correct=pred == yt,
                  metrics=classification_report(yt, pred, output_dict=True, zero_division=0),
                  matrix=confusion_matrix(yt, pred), labels=best.classes_.copy())
    if CSV.exists():
        df = pd.read_csv(CSV, keep_default_na=False, dtype={"label": str})
        rows = df[COLUMNS].apply(pd.to_numeric, errors="coerce").to_numpy()
        valid = np.isfinite(rows).all(1) & (np.ptp(rows[:, ::3], axis=1) > 1e-6)
        x = np.vstack((x, normalize(rows[valid])))
        y = np.concatenate((y, df.label.to_numpy()[valid]))
        if benchmarks:
            best.fit(*mirror(x, y))
        else:
            best.fit(x, y)
    report["counts"] = pd.Series(y).value_counts().sort_index().to_dict()
    MODEL.parent.mkdir(exist_ok=True)
    tmp = output.with_suffix(".tmp")
    joblib.dump((best, report), tmp, compress=3)
    tmp.replace(output)
    print(scores, report["name"], report["metrics"]["accuracy"], report["latency"])


if __name__ == "__main__":
    train()
