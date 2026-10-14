
import csv
from pathlib import Path
from collections import Counter

import numpy as np

from features import make_cnn_input


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


# ============================================================
# MAIN CHECK
# ============================================================

def main():
    print("=" * 60)
    print("CNN DATASET DIAGNOSTICS - STEP 1")
    print("=" * 60)

    # Check dataset files
    if not LABELS_FILE.exists():
        print("\nERROR: labels.csv was not found.")
        print("Expected location:", LABELS_FILE)
        return

    if not CLIPS_DIR.exists():
        print("\nERROR: clips folder was not found.")
        print("Expected location:", CLIPS_DIR)
        return

    # Read labels
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    print("\n1. DATASET SIZE")
    print("-" * 40)
    print("Total label records:", len(rows))

    # Check label meanings and counts
    print("\n2. LABEL CHECK")
    print("-" * 40)

    label_counts = Counter()

    for row in rows:
        try:
            label_counts[int(row["label"])] += 1
        except (ValueError, KeyError):
            print("Invalid label record:", row)

    print("Label counts:", dict(label_counts))
    print("Expected: 0 = Cover Audio, 1 = Stego Audio")

    if 0 not in label_counts or 1 not in label_counts:
        print("WARNING: One or both classes are missing.")
    elif label_counts[0] != label_counts[1]:
        print("WARNING: Class counts are unequal.")
    else:
        print("Both classes are present with equal counts.")

    # Check train/test splits
    print("\n3. TRAIN/TEST SPLIT")
    print("-" * 40)

    split_counts = Counter(
        row.get("split", "missing") for row in rows
    )
    print("Split counts:", dict(split_counts))

    # Inspect spectrograms
    print("\n4. CNN FEATURE CHECK")
    print("-" * 40)

    feature_counts = Counter()
    feature_means = {0: [], 1: []}
    feature_stds = {0: [], 1: []}
    feature_errors = 0
    missing_files = 0
    checked = 0

    # Check up to 10 available files from each class
    for label in (0, 1):
        class_rows = [
            row for row in rows
            if row.get("label", "").strip() == str(label)
        ]

        print(
            f"\nChecking {'Cover' if label == 0 else 'Stego'} samples..."
        )

        for row in class_rows[:10]:
            audio_path = CLIPS_DIR / row["filename"]

            if not audio_path.exists():
                print("MISSING:", audio_path.name)
                missing_files += 1
                continue

            try:
                audio_bytes = audio_path.read_bytes()
                features = make_cnn_input(audio_bytes)

                print(
                    f"{audio_path.name}: "
                    f"shape={features.shape}, "
                    f"min={features.min():.4f}, "
                    f"max={features.max():.4f}, "
                    f"mean={features.mean():.4f}, "
                    f"std={features.std():.4f}"
                )

                if not np.isfinite(features).all():
                    print("WARNING: NaN or infinite feature values.")

                feature_counts[label] += 1
                feature_means[label].append(float(features.mean()))
                feature_stds[label].append(float(features.std()))
                checked += 1

            except Exception as error:
                feature_errors += 1
                print(
                    f"ERROR processing {audio_path.name}: "
                    f"{type(error).__name__}: {error}"
                )

    print("\n5. SUMMARY")
    print("-" * 40)
    print("Successfully checked files:", checked)
    print("Missing files:", missing_files)
    print("Feature errors:", feature_errors)

    for label, name in [(0, "Cover Audio"), (1, "Stego Audio")]:
        if feature_means[label]:
            print(f"\n{name}:")
            print(
                "Average spectrogram mean:",
                f"{np.mean(feature_means[label]):.6f}"
            )
            print(
                "Average spectrogram standard deviation:",
                f"{np.mean(feature_stds[label]):.6f}"
            )

    print("\nExpected feature shape: (1, 128, 128, 1)")
    print("\nSTEP 1 COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
