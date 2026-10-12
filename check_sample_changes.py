
import wave
from pathlib import Path
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"


def read_pcm16(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM WAV")
        return np.frombuffer(
            wav.readframes(wav.getnframes()),
            dtype="<i2"
        ).copy()


def main():
    print("=" * 60)
    print("INDIVIDUAL PCM CHANGE ANALYSIS - STEP 11")
    print("=" * 60)

    clean_path = CLIPS_DIR / "0001_0000_clean.wav"
    stego_path = CLIPS_DIR / "0001_0000_stego.wav"

    if not clean_path.exists() or not stego_path.exists():
        raise FileNotFoundError("Could not find the example clean/stego pair.")

    clean = read_pcm16(clean_path).astype(np.int32)
    stego = read_pcm16(stego_path).astype(np.int32)

    if clean.shape != stego.shape:
        raise ValueError("Clean and stego sample counts differ.")

    delta = stego - clean
    changed = delta != 0
    changed_values = delta[changed]

    print("Total samples:", len(clean))
    print("Changed samples:", int(np.sum(changed)))
    print("Unchanged samples:", int(np.sum(~changed)))

    if len(changed_values):
        values, counts = np.unique(changed_values, return_counts=True)
        print("\nSample change values:")
        for value, count in zip(values, counts):
            print(f"{value:+d}: {count} samples")

        print("\nAll changes are +/-1:", bool(np.all(np.abs(changed_values) == 1)))

        clean_lsb = np.bitwise_and(clean, 1)
        stego_lsb = np.bitwise_and(stego, 1)
        print("Changed samples with changed LSB:",
              int(np.sum(clean_lsb[changed] != stego_lsb[changed])))

    print("\nFirst 20 changed sample positions:")
    positions = np.flatnonzero(changed)[:20]
    for pos in positions:
        print(
            f"Index {pos:5d}: "
            f"cover={clean[pos]:7d}, "
            f"stego={stego[pos]:7d}, "
            f"delta={delta[pos]:+d}"
        )

    print("\nSTEP 11 COMPLETE")


if __name__ == "__main__":
    main()
