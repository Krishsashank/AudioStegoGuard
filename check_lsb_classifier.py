
import csv
import wave
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM")
        if wav.getnchannels() != 1:
            raise ValueError("Expected mono audio")
        raw = wav.readframes(wav.getnframes())

    return np.frombuffer(raw, dtype="<i2").copy()


def extract_features(path):
    samples = read_samples(path)
    bits = (samples.view(np.uint16) & 1).astype(np.float32)

    if len(bits) < 2:
        raise ValueError("Audio is too short")

    # Features calculated from raw LSB patterns.
    return [
        float(np.mean(bits)),
        float(np.mean(bits[1:] != bits[:-1])),
        float(np.mean(bits == 1)),
        float(np.mean(bits == 0)),
        float(np.std(bits)),
        float(np.mean(bits[2:] != bits[:-2])),
        float(np.mean(bits[3:] != bits[:-3])),
        float(np.mean(bits[4:] != bits[:-4])),
    ]


def main():
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    X, y, groups = [], [], []
    skipped = 0

    print("=" * 60)
    print("LSB CLASSIFIER BASELINE - STEP 10")
    print("=" * 60)

    for row in rows:
        path = CLIPS_DIR / row["filename"]

        if not path.exists():
            skipped += 1
            continue

        try:
            X.append(extract_features(path))
            y.append(int(row["label"]))

            # Match clean/stego versions of the same source recording.
            groups.append(row["filename"].split("_")[0])
        except Exception as exc:
            skipped += 1
            print("Skipping", path.name, "-", exc)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)
    groups = np.asarray(groups)

    if len(X) == 0 or len(np.unique(y)) != 2:
        raise RuntimeError("Could not load both classes.")

    # Split by source recording so paired samples cannot leak across sets.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42,
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    print("Samples loaded:", len(X))
    print("Skipped files:", skipped)
    print("Feature count:", X.shape[1])
    print("Train samples:", len(train_idx))
    print("Test samples:", len(test_idx))
    print("Train label counts:", dict(zip(*np.unique(y_train, return_counts=True))))
    print("Test label counts:", dict(zip(*np.unique(y_test, return_counts=True))))

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("\nTest accuracy:", f"{accuracy_score(y_test, predictions) * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Cover Audio", "Stego Audio"],
        zero_division=0,
        digits=4,
    ))

    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nFeature importances:")
    for index, importance in enumerate(model.feature_importances_):
        print(f"Feature {index + 1}: {importance:.4f}")

    print("\nSTEP 10 COMPLETE")


if __name__ == "__main__":
    main()
