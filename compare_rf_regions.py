
import wave
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.metrics import classification_report

BASE_DIR = Path(__file__).resolve().parent
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"

REGION_SIZE = 624


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2").copy()


def extract_features(samples):
    bits = samples.view(np.uint16) & 1
    bits = bits.astype(np.float64)

    if len(bits) < 2:
        return [0.0, 0.0, 0.0, 0.0]

    ones_ratio = np.mean(bits)
    transition_rate = np.mean(bits[1:] != bits[:-1])

    p0 = 1.0 - ones_ratio
    p1 = ones_ratio
    entropy = 0.0

    for p in (p0, p1):
        if p > 0:
            entropy -= p * np.log2(p)

    autocorrelation = 0.0
    left, right = bits[:-1], bits[1:]

    if np.std(left) > 0 and np.std(right) > 0:
        autocorrelation = np.corrcoef(left, right)[0, 1]

    return [
        ones_ratio,
        transition_rate,
        entropy,
        autocorrelation,
    ]


def main():
    df = pd.read_csv(LABELS_FILE)

    X_full, X_region = [], []
    y, splits, sources = [], [], []

    print("Loading LSB features...")

    for _, row in df.iterrows():
        path = CLIPS_DIR / str(row["filename"])

        if not path.exists():
            continue

        samples = read_samples(path)

        if len(samples) < REGION_SIZE:
            continue

        X_full.append(extract_features(samples))
        X_region.append(extract_features(samples[:REGION_SIZE]))
        y.append(int(row["label"]))
        splits.append(str(row["split"]).lower().strip())
        sources.append(str(row["source_file"]))

    X_full = np.asarray(X_full)
    X_region = np.asarray(X_region)
    y = np.asarray(y)
    splits = np.asarray(splits)

    train_mask = splits == "train"
    test_mask = splits == "test"

    print("Total samples:", len(y))
    print("Training samples:", int(train_mask.sum()))
    print("Testing samples:", int(test_mask.sum()))

    for name, X in (
        ("Entire clip", X_full),
        ("First 624 samples", X_region),
    ):
        model = RandomForestClassifier(
            n_estimators=800,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features=None,
            bootstrap=True,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )

        model.fit(X[train_mask], y[train_mask])
        pred = model.predict(X[test_mask])

        print("\n" + "=" * 55)
        print(name)
        print("=" * 55)
        print(f"Accuracy: {accuracy_score(y[test_mask], pred) * 100:.2f}%")
        print("Confusion matrix:")
        print(confusion_matrix(y[test_mask], pred))
        print(classification_report(
            y[test_mask],
            pred,
            target_names=["Cover Audio", "Stego Audio"],
            digits=4,
            zero_division=0,
        ))

    print("STEP 22 COMPLETE")


if __name__ == "__main__":
    main()
