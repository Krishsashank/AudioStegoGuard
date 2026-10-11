
import wave
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2").copy()


def read_header(samples):
    bits = samples.view(np.uint16)[:32] & 1
    value = 0

    for bit in bits:
        value = (value << 1) | int(bit)

    return value


def main():
    df = pd.read_csv(LABELS_FILE)
    stego_rows = df[df["label"] == 1]

    lengths = Counter()
    invalid = []
    checked = 0

    for _, row in stego_rows.iterrows():
        path = CLIPS_DIR / str(row["filename"])

        if not path.exists():
            invalid.append((path.name, "missing file"))
            continue

        samples = read_samples(path)
        payload_length = read_header(samples)
        capacity = max(0, (len(samples) - 32) // 8)

        if not 0 < payload_length <= capacity:
            invalid.append((path.name, payload_length))
            continue

        lengths[payload_length] += 1
        checked += 1

    print("=" * 55)
    print("PAYLOAD LENGTH DISTRIBUTION - STEP 23")
    print("=" * 55)
    print("Valid stego files checked:", checked)
    print("Payload length frequencies:")

    for length, count in sorted(lengths.items()):
        print(f"  {length} bytes: {count} files")

    print("Invalid or missing files:", len(invalid))

    for item in invalid[:10]:
        print(" ", item)

    print("STEP 23 COMPLETE")


if __name__ == "__main__":
    main()
