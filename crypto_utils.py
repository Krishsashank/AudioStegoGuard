from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

import os


# ============================================================
# CONSTANTS
# ============================================================

SALT_SIZE = 16
NONCE_SIZE = 12
KEY_SIZE = 32

PBKDF2_ITERATIONS = 200_000


# ============================================================
# DERIVE KEY
# ============================================================

def derive_key(password, salt):

    if not password:
        raise ValueError(
            "Password cannot be empty."
        )

    if isinstance(password, str):
        password = password.encode("utf-8")

    kdf = PBKDF2HMAC(
        algorithm=hashes.SHA256(),
        length=KEY_SIZE,
        salt=salt,
        iterations=PBKDF2_ITERATIONS
    )

    return kdf.derive(password)


# ============================================================
# ENCRYPT BYTES
# ============================================================

def encrypt_bytes(data, password):

    if not data:
        raise ValueError(
            "Data cannot be empty."
        )

    salt = os.urandom(
        SALT_SIZE
    )

    nonce = os.urandom(
        NONCE_SIZE
    )

    key = derive_key(
        password,
        salt
    )

    aes = AESGCM(key)

    ciphertext = aes.encrypt(
        nonce,
        data,
        None
    )

    # Package:
    # SALT + NONCE + CIPHERTEXT + TAG
    return (
        salt +
        nonce +
        ciphertext
    )


# ============================================================
# DECRYPT BYTES
# ============================================================

def decrypt_bytes(package, password):

    if not package:
        raise ValueError(
            "Encrypted data is empty."
        )

    minimum_size = (
        SALT_SIZE +
        NONCE_SIZE +
        16
    )

    if len(package) < minimum_size:

        raise ValueError(
            "Invalid encrypted package."
        )

    salt = package[
        :SALT_SIZE
    ]

    nonce = package[
        SALT_SIZE:
        SALT_SIZE + NONCE_SIZE
    ]

    ciphertext = package[
        SALT_SIZE + NONCE_SIZE:
    ]

    key = derive_key(
        password,
        salt
    )

    aes = AESGCM(key)

    try:

        plaintext = aes.decrypt(
            nonce,
            ciphertext,
            None
        )

    except Exception as exc:

        raise ValueError(
            "Incorrect password or corrupted hidden message."
        ) from exc

    return plaintext


# ============================================================
# MESSAGE ENCRYPTION
# ============================================================

def encrypt_message(
    message,
    password
):

    if not message:
        raise ValueError(
            "Message cannot be empty."
        )

    return encrypt_bytes(
        message.encode("utf-8"),
        password
    )


# ============================================================
# MESSAGE DECRYPTION
# ============================================================

def decrypt_message(
    package,
    password
):

    plaintext = decrypt_bytes(
        package,
        password
    )

    try:

        return plaintext.decode(
            "utf-8"
        )

    except UnicodeDecodeError as exc:

        raise ValueError(
            "Decrypted data is not valid text."
        ) from exc