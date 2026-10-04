
from crypto_utils import encrypt_message, decrypt_message

print("=" * 55)
print("AES-256-GCM ENCRYPTION/DECRYPTION TEST")
print("=" * 55)

message = "Secure Audio Communication Test"
password = "TestPassword123!"

try:
    encrypted = encrypt_message(message, password)
    print("Encryption successful: True")
    print("Encrypted package size:", len(encrypted), "bytes")

    decrypted = decrypt_message(encrypted, password)
    print("Decryption successful:", True)
    print("Original message:", message)
    print("Recovered message:", decrypted)
    print("Messages match:", message == decrypted)

    try:
        decrypt_message(encrypted, "WrongPassword123!")
        print("Wrong-password rejection: False")
    except ValueError:
        print("Wrong-password rejection: True")

except Exception as exc:
    print("Test failed:", exc)

print("\nSTEP 18 COMPLETE")
