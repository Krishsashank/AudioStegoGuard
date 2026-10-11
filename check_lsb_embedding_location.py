
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"

WINDOW_SIZE = 1000
NUM_PAIRS = 10


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM WAV")
        raw = wav.readframes(wav.getnframes())

    return np.frombuffer(raw, dtype="<i2").copy()


def main():
    print("=" * 65)
    print("EMBEDDING LOCATION CHECK - STEP 14")
    print("=" * 65)

    for index in range(1, NUM_PAIRS + 1):
        stem = f"{index:04d}_0000"
        clean_path = CLIPS_DIR / f"{stem}_clean.wav"
        stego_path = CLIPS_DIR / f"{stem}_stego.wav"

        if not clean_path.exists() or not stego_path.exists():
            print(f"\n{stem}: pair missing")
            continue

        clean = read_samples(clean_path)
        stego = read_samples(stego_path)

        if clean.shape != stego.shape:
            print(f"\n{stem}: sample shapes differ")
            continue

        clean_lsb = clean.view(np.uint16) & 1
        stego_lsb = stego.view(np.uint16) & 1
        flips = clean_lsb != stego_lsb

        total_flips = int(np.sum(flips))
        nonzero_windows = []

        for start in range(0, len(flips), WINDOW_SIZE):
            end = min(start + WINDOW_SIZE, len(flips))
            count = int(np.sum(flips[start:end]))

            if count:
                nonzero_windows.append(
                    (start, end - 1, count)
                )

        print(f"\nPair: {stem}")
        print("Total flips:", total_flips)
        print("Windows containing flips:", len(nonzero_windows))

        for start, end, count in nonzero_windows:
            print(
                f"  Samples {start}-{end}: "
                f"{count} flips "
                f"({100 * count / (end - start + 1):.2f}%)"
            )

    print("\nSTEP 14 COMPLETE")


if __name__ == "__main__":
    main()
