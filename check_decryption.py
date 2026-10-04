
from pathlib import Path

from stego import extract_payload
from crypto_utils import decrypt_message

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"


def main():
    print("=" * 60)
    print("EXTRACTION + DECRYPTION CHECK - STEP 18")
    print("=" * 60)

    password = input("Enter the original encryption password: ")

    for index in range(1, 4):
        name = f"{index:04d}_0000_stego.wav"
        path = CLIPS_DIR / name

        if not path.exists():
            print(f"\nMissing file: {name}")
            continue

        try:
            encrypted_package = extract_payload(
                path.read_bytes(),
                method="lsb"
            )

            message = decrypt_message(
                encrypted_package,
                password
            )

            print(f"\nFile: {name}")
            print("Decryption successful: True")
            print("Recovered message:", message)

        except Exception as exc:
            print(f"\nFile: {name}")
            print("Decryption successful: False")
            print("Error:", exc)

    print("\nSTEP 18 COMPLETE")


if __name__ == "__main__":
    main()
