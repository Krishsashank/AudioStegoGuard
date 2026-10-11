
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype="<i2").copy()


def lsb_stats(samples):
    bits = samples.view(np.uint16) & 1

    if len(bits) < 2:
        return 0.0, 0.0, 0.0

    ones_ratio = float(np.mean(bits))
    transitions = float(np.mean(bits[1:] != bits[:-1]))
    entropy = 0.0

    for probability in (1 - ones_ratio, ones_ratio):
        if probability > 0:
            entropy -= probability * np.log2(probability)

    return ones_ratio, transitions, entropy


def main():
    print("=" * 65)
    print("LSB REGION COMPARISON - STEP 21")
    print("=" * 65)

    for index in range(1, 11):
        clean_path = CLIPS_DIR / f"{index:04d}_0000_clean.wav"
        stego_path = CLIPS_DIR / f"{index:04d}_0000_stego.wav"

        if not clean_path.exists() or not stego_path.exists():
            print(f"Skipping pair {index:04d}: file missing")
            continue

        clean = read_samples(clean_path)
        stego = read_samples(stego_path)

        print(f"\nPair {index:04d}")

        for region_name, start, end in (
            ("First 624 samples", 0, 624),
            ("Remaining samples", 624, len(clean)),
            ("Entire clip", 0, len(clean)),
        ):
            clean_stats = lsb_stats(clean[start:end])
            stego_stats = lsb_stats(stego[start:end])

            print(f"  {region_name}:")
            print("    Cover  ones/transitions/entropy:",
                  tuple(round(v, 5) for v in clean_stats))
            print("    Stego  ones/transitions/entropy:",
                  tuple(round(v, 5) for v in stego_stats))


if __name__ == "__main__":
    main()
