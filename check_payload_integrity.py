    
import wave
from pathlib import Path

from stego import extract_payload, MAGIC

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"


def main():
    print("=" * 60)
    print("PAYLOAD EXTRACTION INTEGRITY CHECK - STEP 17")
    print("=" * 60)

    for index in range(1, 4):
        name = f"{index:04d}_0000_stego.wav"
        path = CLIPS_DIR / name

        if not path.exists():
            print(f"\nMissing file: {name}")
            continue

        try:
            wav_bytes = path.read_bytes()

            # Extract the encrypted package using your stego.py
            encrypted_package = extract_payload(
                wav_bytes,
                method="lsb"
            )

            print(f"\nFile: {name}")
            print("Extraction successful: True")
            print("Extracted package size:",
                  len(encrypted_package), "bytes")
            print("MAGIC header present:",
                  encrypted_package.startswith(MAGIC))
            print("Encrypted package is non-empty:",
                  len(encrypted_package) > 0)

        except Exception as exc:
            print(f"\nFile: {name}")
            print("Extraction successful: False")
            print("Error:", exc)

    print("\nSTEP 17 COMPLETE")


if __name__ == "__main__":
    main()
