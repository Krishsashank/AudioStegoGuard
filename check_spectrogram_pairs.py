
import csv
from pathlib import Path

import numpy as np

from features import make_cnn_input


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("CNN SPECTROGRAM PAIR COMPARISON - STEP 2")
    print("=" * 65)

    if not LABELS_FILE.exists():
        print("ERROR: labels.csv not found:", LABELS_FILE)
        return

    # Read dataset labels
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    # Create filename lookup
    filename_lookup = {
        row["filename"]: row
        for row in rows
    }

    # Match each stego file with its clean counterpart
    pairs = []

    for row in rows:
        stego_name = row["filename"]

        if not stego_name.endswith("_stego.wav"):
            continue

        clean_name = stego_name.replace(
            "_stego.wav",
            "_clean.wav"
        )

        clean_row = filename_lookup.get(clean_name)

        if clean_row is not None:
            pairs.append((clean_row, row))

    if not pairs:
        print("ERROR: No matching clean/stego filename pairs found.")
        print("Check the filenames in labels.csv.")
        return

    print("\nMatching pairs found:", len(pairs))
    print("Checking up to 20 pairs...\n")

    exact_matches = 0
    changed_pairs = 0
    failed_pairs = 0

    all_mean_differences = []
    all_changed_fractions = []

    for index, (clean_row, stego_row) in enumerate(pairs[:20], start=1):
        clean_path = CLIPS_DIR / clean_row["filename"]
        stego_path = CLIPS_DIR / stego_row["filename"]

        print("-" * 65)
        print(f"PAIR {index}")
        print("Cover:", clean_path.name)
        print("Stego:", stego_path.name)

        if not clean_path.exists() or not stego_path.exists():
            print("ERROR: One or both files are missing.")
            failed_pairs += 1
            continue

        try:
            clean_bytes = clean_path.read_bytes()
            stego_bytes = stego_path.read_bytes()

            clean_features = make_cnn_input(clean_bytes)
            stego_features = make_cnn_input(stego_bytes)

            print("Cover shape:", clean_features.shape)
            print("Stego shape:", stego_features.shape)

            if clean_features.shape != stego_features.shape:
                print("ERROR: Feature shapes do not match.")
                failed_pairs += 1
                continue

            difference = np.abs(
                clean_features.astype(np.float64)
                - stego_features.astype(np.float64)
            )

            mean_difference = float(np.mean(difference))
            max_difference = float(np.max(difference))

            changed_fraction = float(
                np.mean(difference > 1e-6)
            )

            identical = np.array_equal(
                clean_features,
                stego_features
            )

            print("Exactly identical:", identical)
            print(f"Mean absolute difference: {mean_difference:.10f}")
            print(f"Maximum difference      : {max_difference:.10f}")
            print(f"Changed feature fraction: {changed_fraction * 100:.4f}%")

            all_mean_differences.append(mean_difference)
            all_changed_fractions.append(changed_fraction)

            if identical:
                exact_matches += 1
            else:
                changed_pairs += 1

        except Exception as error:
            failed_pairs += 1
            print(
                f"ERROR: {type(error).__name__}: {error}"
            )

    print("\n" + "=" * 65)
    print("STEP 2 SUMMARY")
    print("=" * 65)

    print("Pairs examined:", min(len(pairs), 20))
    print("Identical spectrogram pairs:", exact_matches)
    print("Different spectrogram pairs:", changed_pairs)
    print("Failed pairs:", failed_pairs)

    if all_mean_differences:
        print(
            "Average mean absolute difference:",
            f"{np.mean(all_mean_differences):.10f}"
        )

        print(
            "Average changed feature fraction:",
            f"{np.mean(all_changed_fractions) * 100:.4f}%"
        )

    print("\nSTEP 2 COMPLETE")


if __name__ == "__main__":
    main()
