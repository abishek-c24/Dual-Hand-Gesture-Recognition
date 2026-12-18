"""Train the original dense architecture or its random forest baseline."""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

from gestures import DATA, OUTPUT, dataset, holdout


def train_ann(x, y, test, labels, epochs):
    import tensorflow as tf
    from tensorflow.keras.layers import BatchNormalization, Dense, Dropout, Input

    tf.keras.utils.set_random_seed(42)
    scaler = StandardScaler().fit(x[~test])
    scaled = scaler.transform(x)
    model = tf.keras.Sequential([
        Input(shape=(27,)),
        Dense(256, activation="relu"), BatchNormalization(), Dropout(0.3),
        Dense(128, activation="relu"), BatchNormalization(), Dropout(0.3),
        Dense(64, activation="relu"), BatchNormalization(), Dropout(0.2),
        Dense(32, activation="relu"), Dropout(0.2),
        Dense(len(labels), activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    model.fit(scaled[~test], y[~test], epochs=epochs, batch_size=32, verbose=2)
    predictions = model.predict(scaled[test], verbose=0).argmax(axis=1)
    OUTPUT.mkdir(exist_ok=True)
    model.save(OUTPUT / "ann.keras")
    metadata = {"labels": labels.tolist(), "mean": scaler.mean_.tolist(),
                "scale": scaler.scale_.tolist()}
    (OUTPUT / "features.json").write_text(json.dumps(metadata, indent=2))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ann", "rf", "both"], default="ann")
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    x, labels, recordings = dataset(args.data)
    test = holdout(labels, recordings)
    names, y = np.unique(labels, return_inverse=True)
    print(f"Train {sum(~test)} | Test {sum(test)} | Features {x.shape[1]}")
    for method in ("rf", "ann"):
        if args.model not in (method, "both"):
            continue
        if method == "rf":
            model = RandomForestClassifier(n_estimators=200, max_depth=20,
                                           random_state=42, n_jobs=4)
            model.fit(x[~test], y[~test])
            predicted = model.predict(x[test])
        else:
            predicted = train_ann(x, y, test, names, args.epochs)
        print(method.upper())
        print(classification_report(y[test], predicted, target_names=names,
                                    zero_division=0, digits=4))


if __name__ == "__main__":
    main()
