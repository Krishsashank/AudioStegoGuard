
import csv
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError("Expected 16-bit PCM audio")

        raw = wav.readframes(wav.getnframes())

    return np.frombuffer(raw, dtype="<i2").copy()


def calculate_stats(samples):
    # View each signed PCM sample as a 16-bit bit pattern.
    unsigned = samples.view(np.uint16)
    lsb = (unsigned & 1).astype(np.uint8)

    return {
        "lsb_ones": float(np.mean(lsb)),
        "transitions": float(np.mean(lsb[1:] != lsb[:-1])),
        "sample_count": len(samples),
    }


def main():
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    split = "train"
    print("=" * 60)
    print("LSB STATISTICS - STEP 9")
    print("=" * 60)
    print("Using training split only.")

    stats_by_label = {0: [], 1: []}
    checked = 0

    for row in rows:
        if row["split"] != split:
            continue

        label = int(row["label"])
        path = CLIPS_DIR / row["filename"]

        if not path.exists():
            continue

        try:
            samples = read_samples(path)
            stats_by_label[label].append(calculate_stats(samples))
            checked += 1
        except Exception as exc:
            print("ERROR:", path.name, repr(exc))

    print("Files checked:", checked)

    for label, name in [(0, "Cover"), (1, "Stego")]:
        items = stats_by_label[label]

        if not items:
            print(f"No {name} samples were processed.")
            continue

        ones = [item["lsb_ones"] for item in items]
        transitions = [item["transitions"] for item in items]

        print(f"\n{name} audio (label {label})")
        print("Files:", len(items))
        print(f"Mean proportion of LSB ones: {np.mean(ones):.6f}")
        print(f"Mean LSB transition rate   : {np.mean(transitions):.6f}")
        print(f"Std of LSB-one proportions : {np.std(ones):.6f}")
        print(f"Std of transition rates    : {np.std(transitions):.6f}")

    print("\nSTEP 9 COMPLETE")


if __name__ == "__main__":
    main()
