
import csv
import wave
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def read_pcm16(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM WAV")
        return np.frombuffer(
            wav.readframes(wav.getnframes()),
            dtype="<i2"
        ).astype(np.int32)


def extract_features(path):
    samples = read_pcm16(path)
    if len(samples) < 5:
        raise ValueError("Audio is too short")

    # First-order differences preserve local sample relationships.
    diff = np.diff(samples).astype(np.float64)

    # Second-order differences capture changes in the local slope.
    diff2 = np.diff(diff)

    # Summaries and histograms of local PCM differences.
    features = [
        np.mean(diff),
        np.std(diff),
        np.mean(np.abs(diff)),
        np.median(np.abs(diff)),
        np.percentile(np.abs(diff), 90),
        np.percentile(np.abs(diff), 99),
        np.mean(diff2),
        np.std(diff2),
        np.mean(np.abs(diff2)),
    ]

    # Histograms centered around zero capture small-difference patterns.
    hist1, _ = np.histogram(
        diff,
        bins=np.arange(-17.5, 19.5, 1),
        density=True
    )
    hist2, _ = np.histogram(
        diff2,
        bins=np.arange(-17.5, 19.5, 1),
        density=True
    )

    return np.concatenate([
        np.asarray(features, dtype=np.float64),
        hist1,
        hist2
    ])


def main():
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    X, y, groups = [], [], []
    skipped = 0

    print("=" * 60)
    print("LOCAL PCM DIFFERENCE CLASSIFIER - STEP 12")
    print("=" * 60)

    for row in rows:
        path = CLIPS_DIR / row["filename"]
        if not path.exists():
            skipped += 1
            continue

        try:
            X.append(extract_features(path))
            y.append(int(row["label"]))
            groups.append(row["filename"].split("_")[0])
        except Exception as exc:
            skipped += 1
            print("Skipping", path.name, "-", exc)

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int32)
    groups = np.asarray(groups)

    if len(X) == 0 or len(np.unique(y)) != 2:
        raise RuntimeError("Could not load both classes.")

    # Keep each source recording's cover/stego pair in one split.
    from sklearn.model_selection import GroupShuffleSplit
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))

    print("Samples loaded:", len(X))
    print("Skipped files:", skipped)
    print("Features per sample:", X.shape[1])
    print("Train samples:", len(train_idx))
    print("Test samples:", len(test_idx))

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X[train_idx], y[train_idx])
    pred = model.predict(X[test_idx])

    print("\nTest accuracy:", f"{accuracy_score(y[test_idx], pred) * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(
        y[test_idx],
        pred,
        labels=[0, 1],
        target_names=["Cover Audio", "Stego Audio"],
        digits=4,
        zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y[test_idx], pred, labels=[0, 1]))

    print("\nSTEP 12 COMPLETE")


if __name__ == "__main__":
    main()
