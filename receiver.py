import argparse
from pathlib import Path

from crypto_utils import decrypt_message
from steganography import lsb_extract, phase_extract


def main():

    parser = argparse.ArgumentParser(
        description="Secure Audio Steganography Receiver"
    )

    parser.add_argument(
        "--stego",
        required=True,
        help="Stego WAV file"
    )

    parser.add_argument(
        "--password",
        required=True,
        help="Password used during encryption"
    )

    parser.add_argument(
        "--method",
        choices=["lsb", "phase"],
        required=True,
        help="Steganography method"
    )

    args = parser.parse_args()

    stego = Path(args.stego)

    # Check whether stego audio exists
    if not stego.exists():
        raise FileNotFoundError(
            f"Stego file not found: {stego}"
        )

    print()
    print("===================================")
    print("      SECURE AUDIO RECEIVER")
    print("===================================")

    # Step 1: Extract encrypted data
    print()
    print("[1/3] Extracting hidden data...")

    if args.method == "lsb":

        encrypted_data = lsb_extract(
            stego
        )

    else:

        encrypted_data = phase_extract(
            stego
        )

    print(
        f"Extracted encrypted payload: "
        f"{len(encrypted_data)} bytes"
    )

    # Step 2: Decrypt the extracted data
    print()
    print("[2/3] Decrypting secret message...")

    message = decrypt_message(
        encrypted_data,
        args.password
    )

    # Step 3: Display original message
    print()
    print("[3/3] Original secret message:")
    print("-----------------------------------")
    print(message)
    print("-----------------------------------")
    print()
    print("Message successfully recovered!")


if __name__ == "__main__":
    main()