import argparse
from pathlib import Path

from crypto_utils import encrypt_message
from steganography import lsb_embed, phase_embed


def main():

    parser = argparse.ArgumentParser(
        description="Secure Audio Steganography Sender"
    )

    parser.add_argument(
        "--cover",
        required=True,
        help="Original cover WAV file"
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output stego WAV file"
    )

    parser.add_argument(
        "--message",
        required=True,
        help="Secret message to hide"
    )

    parser.add_argument(
        "--password",
        required=True,
        help="Password used for encryption"
    )

    parser.add_argument(
        "--method",
        choices=["lsb", "phase"],
        required=True,
        help="Steganography method"
    )

    args = parser.parse_args()

    cover = Path(args.cover)
    output = Path(args.out)

    # Check whether cover audio exists
    if not cover.exists():
        raise FileNotFoundError(
            f"Cover file not found: {cover}"
        )

    print()
    print("===================================")
    print("       SECURE AUDIO SENDER")
    print("===================================")

    # Step 1: Encrypt the message
    print()
    print("[1/3] Encrypting secret message...")

    encrypted_data = encrypt_message(
        args.message,
        args.password
    )

    print(
        f"Encrypted payload size: "
        f"{len(encrypted_data)} bytes"
    )

    # Step 2: Hide encrypted data inside audio
    print()
    print("[2/3] Hiding encrypted data in audio...")

    if args.method == "lsb":

        lsb_embed(
            cover,
            output,
            encrypted_data
        )

    else:

        phase_embed(
            cover,
            output,
            encrypted_data
        )

    # Step 3: Finish
    print()
    print("[3/3] Finished!")

    print()
    print(
        f"Stego audio saved to:\n{output}"
    )

    print()
    print("The secret message is now hidden inside the audio.")


if __name__ == "__main__":
    main()