import json
import numpy as np
from .core import DATA, MODEL, normalize

MOTION = MODEL.with_name("lstm_model.keras")
LABELS = MOTION.with_suffix(".json")


def split(y, groups):
    # Reserve whole participants, requiring coverage in all three subsets.
    ids = np.unique(groups)
    if len(ids) >= 3:
        rng = np.random.default_rng(42)
        n = max(1, round(len(ids)*.15))
        for _ in range(500):
            order = rng.permutation(ids)
            parts = [np.where(np.isin(groups, p))[0]
                     for p in (order[2*n:], order[n:2*n], order[:n])]
            if all(set(y[i]) == set(y) for i in parts):
                return parts
    raise ValueError("Record each motion with at least three distinct participants.")


def train():
    clips, names, groups = [], [], []
    for path in (DATA / "sequences").glob("*/*/*.npy"):
        clips.append(normalize(np.load(path), motion=True).reshape(30, 63))
        names.append(path.parent.name)
        groups.append(path.parent.parent.name)
    labels, y = np.unique(names, return_inverse=True)
    if len(labels) < 2:
        raise ValueError("Collect at least two motion classes first.")
    a, b, c = split(y, groups)
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    k = tf.keras
    x = np.array(clips)
    model = k.Sequential([
        k.Input((30, 63)), k.layers.LSTM(64, return_sequences=True),
        k.layers.LSTM(128), k.layers.Dense(64, activation="relu"),
        k.layers.Dropout(.4), k.layers.Dense(len(labels), activation="softmax")])
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(x[a], y[a], validation_data=(x[b], y[b]), epochs=60,
              callbacks=[k.callbacks.EarlyStopping(patience=8, restore_best_weights=True)])
    accuracy = model.evaluate(x[c], y[c])[1]
    model.save(MOTION)
    LABELS.write_text(json.dumps(dict(labels=labels.tolist(), accuracy=accuracy)))


if __name__ == "__main__":
    train()
