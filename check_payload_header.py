
import wave
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"


def read_samples(path):
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1:
            raise ValueError("Expected mono 16-bit PCM WAV")
        raw = wav.readframes(wav.getnframes())

    return np.frombuffer(raw, dtype="<i2").copy()


def read_bits_as_int(bits):
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def main():
    print("=" * 60)
    print("EMBEDDED PAYLOAD HEADER CHECK - STEP 16")
    print("=" * 60)

    for index in range(1, 4):
        name = f"{index:04d}_0000_stego.wav"
        path = CLIPS_DIR / name

        if not path.exists():
            print("Missing:", name)
            continue

        samples = read_samples(path)

        if len(samples) < 32:
            print("Audio too short:", name)
            continue

        lsb = samples.view(np.uint16) & 1
        payload_bytes = read_bits_as_int(lsb[:32])

        capacity_bytes = (len(samples) - 32) // 8

        print(f"\nFile: {name}")
        print("Total samples:", len(samples))
        print("Payload length from header:", payload_bytes, "bytes")
        print("Maximum payload capacity:", capacity_bytes, "bytes")
        print("Payload fits:",
              0 < payload_bytes <= capacity_bytes)
        print("Last payload sample index:",
              32 + payload_bytes * 8 - 1)

    print("\nSTEP 16 COMPLETE")


if __name__ == "__main__":
    main()
