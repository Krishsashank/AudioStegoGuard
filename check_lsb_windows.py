
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"

WINDOW_SIZE = 1000


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM WAV")
        raw = wav.readframes(wav.getnframes())

    return np.frombuffer(raw, dtype="<i2").copy()


def main():
    clean_path = CLIPS_DIR / "0001_0000_clean.wav"
    stego_path = CLIPS_DIR / "0001_0000_stego.wav"

    print("=" * 60)
    print("LSB WINDOW ANALYSIS - STEP 13")
    print("=" * 60)

    clean = read_samples(clean_path)
    stego = read_samples(stego_path)

    if clean.shape != stego.shape:
        raise ValueError("Cover and stego sample counts differ.")

    clean_lsb = (clean.view(np.uint16) & 1).astype(np.uint8)
    stego_lsb = (stego.view(np.uint16) & 1).astype(np.uint8)

    flips = clean_lsb != stego_lsb

    print("Total samples:", len(clean))
    print("Total LSB flips:", int(np.sum(flips)))
    print("Window size:", WINDOW_SIZE, "samples")
    print("\nWindow | Sample range | LSB flips | Flip percentage")

    for start in range(0, len(clean), WINDOW_SIZE):
        end = min(start + WINDOW_SIZE, len(clean))
        count = int(np.sum(flips[start:end]))
        percentage = 100.0 * count / (end - start)

        print(
            f"{start // WINDOW_SIZE + 1:6d} | "
            f"{start:5d}-{end - 1:5d} | "
            f"{count:9d} | "
            f"{percentage:8.3f}%"
        )

    print("\nSTEP 13 COMPLETE")


if __name__ == "__main__":
    main()
