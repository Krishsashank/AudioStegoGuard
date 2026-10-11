
import csv
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def read_pcm16(path):
    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frames = wav.readframes(wav.getnframes())

    if sample_width != 2:
        raise ValueError(f"Expected 16-bit PCM, got {sample_width * 8}-bit")

    samples = np.frombuffer(frames, dtype="<i2").copy()

    if channels > 1:
        samples = samples.reshape(-1, channels)

    return samples, sample_rate, channels


def main():
    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    lookup = {row["filename"]: row for row in rows}
    pairs = [
        (row["filename"].replace("_stego.wav", "_clean.wav"), row["filename"])
        for row in rows
        if row["filename"].endswith("_stego.wav")
    ]

    print("=" * 60)
    print("RAW PCM / LSB PAIR CHECK - STEP 8")
    print("=" * 60)
    print("Available stego records:", len(pairs))

    checked = 0

    for clean_name, stego_name in pairs[:10]:
        clean_path = CLIPS_DIR / clean_name
        stego_path = CLIPS_DIR / stego_name

        if clean_name not in lookup or not clean_path.exists() or not stego_path.exists():
            print("Skipping missing pair:", clean_name, stego_name)
            continue

        try:
            clean, clean_rate, clean_channels = read_pcm16(clean_path)
            stego, stego_rate, stego_channels = read_pcm16(stego_path)

            print("\nPair:", clean_name)
            print("Sample rates:", clean_rate, stego_rate)
            print("Channels:", clean_channels, stego_channels)
            print("Sample shapes:", clean.shape, stego.shape)

            if clean.shape != stego.shape:
                print("WARNING: Sample shapes differ; direct comparison skipped.")
                continue

            difference = clean != stego
            changed = int(np.count_nonzero(difference))
            total = clean.size

            clean_lsb = np.bitwise_and(clean.astype(np.int32), 1)
            stego_lsb = np.bitwise_and(stego.astype(np.int32), 1)
            lsb_changes = int(np.count_nonzero(clean_lsb != stego_lsb))

            print(f"Changed sample values: {changed}/{total} ({100 * changed / max(total, 1):.4f}%)")
            print(f"Changed LSB values    : {lsb_changes}/{total} ({100 * lsb_changes / max(total, 1):.4f}%)")
            print("Exactly identical PCM :", np.array_equal(clean, stego))

            checked += 1

        except Exception as exc:
            print(f"ERROR for {clean_name}: {type(exc).__name__}: {exc}")

    print("\nPairs successfully checked:", checked)
    print("STEP 8 COMPLETE")


if __name__ == "__main__":
    main()
