
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from features import make_cnn_input

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def main():
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    train_rows = [r for r in rows if r["split"] == "train"]
    test_rows = [r for r in rows if r["split"] == "test"]

    print("=" * 60)
    print("CNN TRAINING DATA CHECK - STEP 6")
    print("=" * 60)

    for name, subset in [("TRAIN", train_rows), ("TEST", test_rows)]:
        print(f"\n{name} records:", len(subset))
        print("Label counts:", dict(Counter(int(r["label"]) for r in subset)))

    # Examine a balanced sample from the training split.
    sample_rows = []
    for label in (0, 1):
        candidates = [
            r for r in train_rows if int(r["label"]) == label
        ]
        sample_rows.extend(candidates[:30])

    means = {0: [], 1: []}
    stds = {0: [], 1: []}
    missing = 0
    errors = 0

    print("\nInspecting up to 30 training examples per class...")

    for row in sample_rows:
        path = CLIPS_DIR / row["filename"]
        label = int(row["label"])

        if not path.exists():
            missing += 1
            print("MISSING:", path.name)
            continue

        try:
            features = make_cnn_input(path.read_bytes())[0]
            means[label].append(float(np.mean(features)))
            stds[label].append(float(np.std(features)))
        except Exception as exc:
            errors += 1
            print("ERROR:", path.name, repr(exc))

    for label, name in [(0, "Cover"), (1, "Stego")]:
        if means[label]:
            print(f"\n{name} samples successfully checked:", len(means[label]))
            print(f"Average spectrogram mean: {np.mean(means[label]):.8f}")
            print(f"Average spectrogram std : {np.mean(stds[label]):.8f}")

    print("\nMissing files:", missing)
    print("Processing errors:", errors)
    print("\nSTEP 6 COMPLETE")


if __name__ == "__main__":
    main()
