
import csv
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM WAV")
        raw = wav.readframes(wav.getnframes())

    return np.frombuffer(raw, dtype="<i2").copy()


def main():
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    lookup = {row["filename"]: row for row in rows}

    print("=" * 60)
    print("PAYLOAD LENGTH CHECK - STEP 15")
    print("=" * 60)

    for stego_name in [
        "0001_0000_stego.wav",
        "0002_0000_stego.wav",
        "0003_0000_stego.wav",
    ]:
        clean_name = stego_name.replace("_stego.wav", "_clean.wav")
        clean_path = CLIPS_DIR / clean_name
        stego_path = CLIPS_DIR / stego_name

        if (
            clean_name not in lookup
            or stego_name not in lookup
            or not clean_path.exists()
            or not stego_path.exists()
        ):
            print("Missing pair:", stego_name)
            continue

        clean = read_samples(clean_path)
        stego = read_samples(stego_path)

        if clean.shape != stego.shape:
            print("Sample count mismatch:", stego_name)
            continue

        changed = np.flatnonzero(clean != stego)
        last_changed = int(changed[-1]) if len(changed) else -1

        # The embedder writes 32 header bits plus 8 bits per payload byte.
        inferred_payload_bytes = max(0, (last_changed + 1 - 32) // 8)

        print(f"\nPair: {stego_name}")
        print("Total samples:", len(stego))
        print("Changed samples:", len(changed))
        print("Last changed sample index:", last_changed)
        print("Approximate end of embedding:", last_changed + 1)
        print("Approximate encrypted payload bytes:", inferred_payload_bytes)

    print("\nNote: This is an estimate based on changed samples.")
    print("Unchanged bits can occur inside the embedded payload.")
    print("\nSTEP 15 COMPLETE")


if __name__ == "__main__":
    main()
