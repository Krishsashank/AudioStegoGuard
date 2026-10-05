import wave
from io import BytesIO

import numpy as np


# ============================================================
# CONSTANTS
# ============================================================

MAGIC = b"SAC1"

HEADER_SIZE = 4

# Phase coding settings
PHASE_SEGMENT_SIZE = 512
PHASE_CARRIERS = range(8, 24)

# Encryption overhead:
# MAGIC       = 4 bytes
# SALT        = 16 bytes
# NONCE       = 12 bytes
# AES-GCM tag = 16 bytes
PAYLOAD_OVERHEAD = 4 + 16 + 12 + 16


# ============================================================
# WAV VALIDATION
# ============================================================

def validate_wav(wav_bytes):
    """
    Validate that the uploaded file is a supported WAV file.

    Supported format:
    - WAV
    - PCM
    - 16-bit
    - One or more channels
    """

    if not wav_bytes:
        raise ValueError("WAV file is empty.")

    try:
        with wave.open(BytesIO(wav_bytes), "rb") as wf:

            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frame_rate = wf.getframerate()
            frames = wf.getnframes()
            compression = wf.getcomptype()

            if compression != "NONE":
                raise ValueError(
                    "Compressed WAV files are not supported."
                )

            if sample_width != 2:
                raise ValueError(
                    "Only 16-bit PCM WAV files are supported."
                )

            if channels < 1:
                raise ValueError(
                    "WAV file has no audio channels."
                )

            if frame_rate <= 0:
                raise ValueError(
                    "Invalid WAV sample rate."
                )

            if frames <= 0:
                raise ValueError(
                    "WAV file contains no audio samples."
                )

    except wave.Error as exc:
        raise ValueError(
            "Invalid WAV file."
        ) from exc


# ============================================================
# LOAD WAV
# ============================================================

def load_wav(wav_bytes):
    """
    Load WAV bytes and return:
        params
        numpy samples
    """

    validate_wav(wav_bytes)

    with wave.open(BytesIO(wav_bytes), "rb") as wf:

        params = wf.getparams()

        raw_audio = wf.readframes(
            wf.getnframes()
        )

    samples = np.frombuffer(
        raw_audio,
        dtype="<i2"
    ).copy()

    return params, samples


# ============================================================
# WRITE WAV
# ============================================================

def write_wav(params, samples):
    """
    Convert numpy samples back into WAV bytes.
    """

    samples = np.asarray(
        samples,
        dtype=np.int16
    )

    output = BytesIO()

    with wave.open(output, "wb") as wf:

        wf.setnchannels(
            params.nchannels
        )

        wf.setsampwidth(
            params.sampwidth
        )

        wf.setframerate(
            params.framerate
        )

        wf.setcomptype(
            params.comptype,
            params.compname
        )

        wf.writeframes(
            samples.astype("<i2").tobytes()
        )

    return output.getvalue()


# ============================================================
# AUDIO CAPACITY
# ============================================================

def capacity(wav_bytes, method="lsb"):
    """
    Calculate how much encrypted payload can be
    stored inside the WAV file.
    """

    params, samples = load_wav(wav_bytes)

    method = method.lower().strip()

    # --------------------------------------------------------
    # LSB CAPACITY
    # --------------------------------------------------------

    if method == "lsb":

        total_samples = len(samples)

        # First 32 bits are used for the payload length
        available_bits = max(
            0,
            total_samples - 32
        )

        payload_bytes = available_bits // 8

        max_plaintext = max(
            0,
            payload_bytes - PAYLOAD_OVERHEAD
        )

        return {
            "method": "lsb",
            "samples": total_samples,
            "payload_bytes": payload_bytes,
            "max_plaintext_bytes": max_plaintext
        }

    # --------------------------------------------------------
    # PHASE CAPACITY
    # --------------------------------------------------------

    if method == "phase":

        if params.nchannels != 1:
            raise ValueError(
                "Phase coding requires a mono WAV file."
            )

        segments = (
            len(samples) // PHASE_SEGMENT_SIZE
        )

        # Each segment stores 16 bits = 2 bytes
        payload_bytes = max(
            0,
            (segments * 2) - 4
        )

        max_plaintext = max(
            0,
            payload_bytes - PAYLOAD_OVERHEAD
        )

        return {
            "method": "phase",
            "segments": segments,
            "payload_bytes": payload_bytes,
            "max_plaintext_bytes": max_plaintext
        }

    raise ValueError(
        "Unknown steganography method."
    )


# ============================================================
# BYTES → BITS
# ============================================================

def bytes_to_bits(data):
    """
    Convert bytes into a list of bits.
    """

    result = []

    for byte in data:

        for shift in range(7, -1, -1):

            result.append(
                (byte >> shift) & 1
            )

    return result


# ============================================================
# BITS → BYTES
# ============================================================

def bits_to_bytes(bits):
    """
    Convert a list of bits back into bytes.
    """

    if len(bits) % 8 != 0:
        raise ValueError(
            "Bit data is not byte aligned."
        )

    output = bytearray()

    for i in range(
        0,
        len(bits),
        8
    ):

        value = 0

        for bit in bits[i:i + 8]:

            value = (
                (value << 1)
                | int(bit)
            )

        output.append(value)

    return bytes(output)


# ============================================================
# LSB EMBEDDING
# ============================================================

def lsb_embed(samples, data):
    """
    Hide data inside the least significant bit
    of every audio sample.

    First 32 bits:
        payload length

    Remaining bits:
        actual payload
    """

    bits = bytes_to_bits(data)

    required_bits = 32 + len(bits)

    if required_bits > len(samples):

        raise ValueError(
            "Message is too large for this audio file."
        )

    output = samples.copy()

    # --------------------------------------------------------
    # Store payload length in first 32 samples
    # --------------------------------------------------------

    length_bits = bytes_to_bits(
        len(data).to_bytes(
            4,
            "big"
        )
    )

    # --------------------------------------------------------
    # Length + payload
    # --------------------------------------------------------

    all_bits = (
        length_bits + bits
    )

    # --------------------------------------------------------
    # Write bits into LSB
    # --------------------------------------------------------

    for i, bit in enumerate(all_bits):

        output[i] = (
            int(output[i]) & ~1
        ) | int(bit)

    return output


# ============================================================
# LSB EXTRACTION
# ============================================================

def lsb_extract(samples):
    """
    Extract hidden data from LSB audio.
    """

    if len(samples) < 32:

        raise ValueError(
            "Audio file is too small."
        )

    # --------------------------------------------------------
    # Read payload length
    # --------------------------------------------------------

    length_bits = [
        int(samples[i]) & 1
        for i in range(32)
    ]

    length_bytes = bits_to_bytes(
        length_bits
    )

    payload_length = int.from_bytes(
        length_bytes,
        "big"
    )

    # --------------------------------------------------------
    # Calculate maximum possible payload
    # --------------------------------------------------------

    max_payload = (
        len(samples) - 32
    ) // 8

    if (
        payload_length <= 0
        or payload_length > max_payload
    ):

        raise ValueError(
            "No valid hidden message was found."
        )

    # --------------------------------------------------------
    # Read payload bits
    # --------------------------------------------------------

    total_bits = payload_length * 8

    payload_bits = [
        int(samples[32 + i]) & 1
        for i in range(total_bits)
    ]

    return bits_to_bytes(
        payload_bits
    )


# ============================================================
# PHASE CODING EMBEDDING
# ============================================================

def phase_embed(samples, data):
    """
    Hide data using phase coding.

    The audio is divided into 512-sample segments.

    Each segment stores 16 bits using the phase
    of selected FFT frequency bins.
    """

    if len(samples) < PHASE_SEGMENT_SIZE:

        raise ValueError(
            "Audio is too short for phase coding."
        )

    # --------------------------------------------------------
    # Convert data to bits
    # --------------------------------------------------------

    bits = bytes_to_bits(data)

    # --------------------------------------------------------
    # Store data length in first 32 bits
    # --------------------------------------------------------

    length_bits = bytes_to_bits(
        len(data).to_bytes(
            4,
            "big"
        )
    )

    all_bits = (
        length_bits + bits
    )

    # --------------------------------------------------------
    # Phase carriers
    # --------------------------------------------------------

    carriers = list(
        PHASE_CARRIERS
    )

    bits_per_segment = len(
        carriers
    )

    # --------------------------------------------------------
    # Calculate number of segments required
    # --------------------------------------------------------

    segments_needed = int(
        np.ceil(
            len(all_bits)
            / bits_per_segment
        )
    )

    max_segments = (
        len(samples)
        // PHASE_SEGMENT_SIZE
    )

    if segments_needed > max_segments:

        raise ValueError(
            "Message is too large for this audio file."
        )

    # --------------------------------------------------------
    # Work with floating-point samples
    # --------------------------------------------------------

    output = samples.astype(
        np.float64
    ).copy()

    # --------------------------------------------------------
    # Process every segment
    # --------------------------------------------------------

    for segment_index in range(
        segments_needed
    ):

        start = (
            segment_index
            * PHASE_SEGMENT_SIZE
        )

        end = (
            start
            + PHASE_SEGMENT_SIZE
        )

        segment = output[
            start:end
        ]

        # ----------------------------------------------------
        # FFT
        # ----------------------------------------------------

        spectrum = np.fft.rfft(
            segment
        )

        max_abs = np.max(
            np.abs(spectrum)
        )

        magnitude_floor = max(
            1024.0,
            max_abs * 0.01
        )

        # ----------------------------------------------------
        # Store bits using phase
        # ----------------------------------------------------

        for carrier_index, carrier in enumerate(
            carriers
        ):

            bit_index = (
                segment_index
                * bits_per_segment
                + carrier_index
            )

            if bit_index >= len(all_bits):
                break

            bit = all_bits[
                bit_index
            ]

            # IMPORTANT:
            # Correct coefficient assignment
            coefficient = spectrum[
                carrier
            ]

            magnitude = abs(
                coefficient
            )

            magnitude = max(
                magnitude,
                magnitude_floor
            )

            # ------------------------------------------------
            # Bit 0 = phase 0
            # Bit 1 = phase pi
            # ------------------------------------------------

            if bit == 0:

                spectrum[
                    carrier
                ] = magnitude + 0j

            else:

                spectrum[
                    carrier
                ] = -magnitude + 0j

        # ----------------------------------------------------
        # Convert back using inverse FFT
        # ----------------------------------------------------

        reconstructed = np.fft.irfft(
            spectrum,
            n=PHASE_SEGMENT_SIZE
        )

        output[
            start:end
        ] = reconstructed

    # --------------------------------------------------------
    # Convert safely back to 16-bit PCM
    # --------------------------------------------------------

    output = np.clip(
        np.rint(output),
        -32768,
        32767
    ).astype(
        np.int16
    )

    return output


# ============================================================
# PHASE CODING EXTRACTION
# ============================================================

def phase_extract(samples):
    """
    Extract hidden data from phase-coded audio.
    """

    segments = (
        len(samples)
        // PHASE_SEGMENT_SIZE
    )

    if segments <= 0:

        raise ValueError(
            "Audio is too short."
        )

    carriers = list(
        PHASE_CARRIERS
    )

    bits = []

    # --------------------------------------------------------
    # Read every segment
    # --------------------------------------------------------

    for segment_index in range(
        segments
    ):

        start = (
            segment_index
            * PHASE_SEGMENT_SIZE
        )

        end = (
            start
            + PHASE_SEGMENT_SIZE
        )

        segment = samples[
            start:end
        ]

        # ----------------------------------------------------
        # FFT
        # ----------------------------------------------------

        spectrum = np.fft.rfft(
            segment
        )

        # ----------------------------------------------------
        # Read carrier phases
        # ----------------------------------------------------

        for carrier in carriers:

            # Correct syntax:
            coefficient = spectrum[
                carrier
            ]

            # Positive real value = 0
            # Negative real value = 1
            if coefficient.real >= 0:

                bit = 0

            else:

                bit = 1

            bits.append(bit)

    # --------------------------------------------------------
    # Need at least 32 bits for the length
    # --------------------------------------------------------

    if len(bits) < 32:

        raise ValueError(
            "No valid hidden message was found."
        )

    # --------------------------------------------------------
    # Read payload length
    # --------------------------------------------------------

    length_bits = bits[
        :32
    ]

    length_bytes = bits_to_bytes(
        length_bits
    )

    payload_length = int.from_bytes(
        length_bytes,
        "big"
    )

    # --------------------------------------------------------
    # Calculate maximum payload
    # --------------------------------------------------------

    max_payload = max(
        0,
        segments * 2 - 4
    )

    if (
        payload_length <= 0
        or payload_length > max_payload
    ):

        raise ValueError(
            "No valid hidden message was found."
        )

    # --------------------------------------------------------
    # Extract payload
    # --------------------------------------------------------

    payload_bits = bits[
        32:
        32 + payload_length * 8
    ]

    if len(payload_bits) < payload_length * 8:

        raise ValueError(
            "Hidden message is incomplete."
        )

    return bits_to_bytes(
        payload_bits
    )


# ============================================================
# EMBED ENCRYPTED PAYLOAD
# ============================================================

def embed_payload(
    wav_bytes,
    encrypted_package,
    method="lsb"
):
    """
    Embed an encrypted message package
    into the WAV file.

    Returns:
        stego WAV bytes
    """

    method = method.lower().strip()

    # --------------------------------------------------------
    # Load original WAV
    # --------------------------------------------------------

    params, samples = load_wav(
        wav_bytes
    )

    # --------------------------------------------------------
    # Add MAGIC header
    # --------------------------------------------------------

    payload = (
        MAGIC + encrypted_package
    )

    # --------------------------------------------------------
    # Check capacity
    # --------------------------------------------------------

    info = capacity(
        wav_bytes,
        method
    )

    payload_size = len(
        payload
    )

    available_size = info[
        "payload_bytes"
    ]

    if payload_size > available_size:

        raise ValueError(
            "Encrypted message is too large "
            "for this audio file. "
            f"Available capacity: "
            f"{available_size} bytes, "
            f"required: "
            f"{payload_size} bytes."
        )

    # ========================================================
    # LSB METHOD
    # ========================================================

    if method == "lsb":

        stego_samples = lsb_embed(
            samples,
            payload
        )

    # ========================================================
    # PHASE METHOD
    # ========================================================

    elif method == "phase":

        if params.nchannels != 1:

            raise ValueError(
                "Phase coding requires "
                "a mono WAV file."
            )

        stego_samples = phase_embed(
            samples,
            payload
        )

    # ========================================================
    # INVALID METHOD
    # ========================================================

    else:

        raise ValueError(
            "Unknown steganography method. "
            "Choose 'lsb' or 'phase'."
        )

    # --------------------------------------------------------
    # Create final WAV
    # --------------------------------------------------------

    stego_wav = write_wav(
        params,
        stego_samples
    )

    return stego_wav


# ============================================================
# EXTRACT ENCRYPTED PAYLOAD
# ============================================================

def extract_payload(
    wav_bytes,
    method="lsb"
):
    """
    Extract encrypted payload from a stego WAV.
    """

    method = method.lower().strip()

    # --------------------------------------------------------
    # Load WAV
    # --------------------------------------------------------

    params, samples = load_wav(
        wav_bytes
    )

    # ========================================================
    # LSB EXTRACTION
    # ========================================================

    if method == "lsb":

        payload = lsb_extract(
            samples
        )

    # ========================================================
    # PHASE EXTRACTION
    # ========================================================

    elif method == "phase":

        if params.nchannels != 1:

            raise ValueError(
                "Phase coding requires "
                "a mono WAV file."
            )

        payload = phase_extract(
            samples
        )

    # ========================================================
    # INVALID METHOD
    # ========================================================

    else:

        raise ValueError(
            "Unknown steganography method. "
            "Choose 'lsb' or 'phase'."
        )

    # --------------------------------------------------------
    # Verify MAGIC header
    # --------------------------------------------------------

    if not payload.startswith(MAGIC):

        raise ValueError(
            "No valid hidden message was found. "
            "Check the steganography method."
        )

    # --------------------------------------------------------
    # Remove MAGIC header
    # --------------------------------------------------------

    encrypted_package = payload[
        len(MAGIC):
    ]

    if not encrypted_package:

        raise ValueError(
            "Hidden encrypted message is empty."
        )

    return encrypted_package
