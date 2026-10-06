
import numpy as np

# Segment size used to divide audio for phase coding.
from config import PHASE_SEGMENT_LENGTH

# Functions to read and write WAV audio files.
from audio_utils import read_wav, write_wav


# A 32-bit header stores the hidden message length in bits.
# 32 bits = 4 bytes.
HEADER_BITS = 32


# ============================================================
# BYTE AND BIT CONVERSION
# ============================================================

def bytes_to_bits(data: bytes):
    """
    Convert bytes into a list of bits.
    """

    bits = []

    # Each byte contains 8 bits.
    for byte in data:

        # Extract bits from most significant to least significant.
        # Example: 5 becomes 00000101.
        for i in range(7, -1, -1):

            # Right shift and & 1 extracts one bit.
            bits.append((byte >> i) & 1)

    return bits


def bits_to_bytes(bits):
    """
    Convert a list of bits back into bytes.
    """

    # A complete byte requires exactly 8 bits.
    if len(bits) % 8 != 0:
        raise ValueError("Number of bits must be divisible by 8.")

    output = bytearray()

    # Process the bit list in groups of 8.
    for i in range(0, len(bits), 8):

        value = 0

        for bit in bits[i:i + 8]:

            # Shift existing bits left and add the next bit.
            value = (value << 1) | int(bit)

        # Store the resulting byte.
        output.append(value)

    return bytes(output)


# ============================================================
# PAYLOAD HEADER
# ============================================================

def make_payload(data: bytes):
    """
    Add a 32-bit big-endian length header before the message.
    """

    # Four bytes can represent lengths from 0 to 2^32 - 1.
    if len(data) >= 2**32:
        raise ValueError("Payload is too large.")

    # Store the payload length in 4 bytes.
    # Big-endian means the most significant byte comes first.
    header = len(data).to_bytes(4, byteorder="big")

    # Format: [4-byte length header][actual hidden data].
    return header + data


def parse_payload(raw_data: bytes):
    """
    Read the length header and recover the actual payload.
    """

    # The first four bytes must contain the header.
    if len(raw_data) < 4:
        raise ValueError("No valid hidden message header found.")

    # Read the payload length from the first four bytes.
    length = int.from_bytes(
        raw_data[:4],
        byteorder="big"
    )

    # Ensure the specified message length is available.
    if length > len(raw_data) - 4:
        raise ValueError(
            "Hidden message is incomplete or the file has no valid message."
        )

    # Return only the hidden data, excluding the header.
    return raw_data[4:4 + length]


# ============================================================
# LSB STEGANOGRAPHY
# ============================================================

def lsb_capacity(samples):
    """
    Calculate maximum payload bytes using one LSB per sample.
    """

    # Each audio sample can store one bit.
    # Divide available bits by 8 to get bytes.
    # Subtract 4 bytes reserved for the length header.
    return max(0, (len(samples) // 8) - 4)


def lsb_embed_samples(samples, data: bytes):
    """
    Hide data inside audio samples using the least significant bit.
    """

    # Add the message length before converting everything to bits.
    payload = make_payload(data)
    bits = bytes_to_bits(payload)

    # Check whether the audio has enough capacity.
    capacity = lsb_capacity(samples)

    if len(data) > capacity:
        raise ValueError(
            f"Payload too large for LSB method. "
            f"Maximum payload: {capacity} bytes."
        )

    # Copy the original samples to avoid modifying the input array.
    output = samples.copy()

    # Embed one payload bit in each audio sample.
    for index, bit in enumerate(bits):

        # -2 in int16 has all bits set except the last bit.
        # AND clears the sample's LSB.
        # OR inserts the required message bit.
        output[index] = (
            output[index] & np.int16(-2)
        ) | np.int16(bit)

    return output


def lsb_extract_samples(samples):
    """
    Recover the hidden message from audio sample LSBs.
    """

    # The first 32 samples contain 32 header bits.
    if len(samples) < HEADER_BITS:
        raise ValueError("Audio is too short for an LSB header.")

    # Extract the first 32 least significant bits.
    header_bits = [
        int(samples[i]) & 1
        for i in range(HEADER_BITS)
    ]

    # Convert header bits into four bytes.
    header = bits_to_bytes(header_bits)

    # Decode the hidden payload length.
    length = int.from_bytes(
        header,
        byteorder="big"
    )

    # Required capacity includes the 32-bit header
    # and all bits of the hidden message.
    total_bits = HEADER_BITS + length * 8

    # Prevent reading beyond the available samples.
    if total_bits > len(samples):
        raise ValueError(
            "No valid hidden message found or message is incomplete."
        )

    # Extract the header and payload bits.
    bits = [
        int(samples[i]) & 1
        for i in range(total_bits)
    ]

    # Convert the extracted bits back into bytes.
    raw = bits_to_bytes(bits)

    # Remove the header and return the actual payload.
    return parse_payload(raw)


def lsb_embed(cover_path, output_path, data: bytes):
    """
    Read a cover WAV file, embed data, and save the stego WAV.
    """

    # Read samples, sample rate, and channel count.
    samples, sample_rate, channels = read_wav(cover_path)

    # Embed the message into the samples.
    output = lsb_embed_samples(samples, data)

    # Save the modified samples as a WAV file.
    write_wav(
        output_path,
        output,
        sample_rate,
        channels
    )


def lsb_extract(stego_path):
    """
    Read a stego WAV file and extract the hidden payload.
    """

    # Load the samples from the modified audio.
    # Underscores indicate unused return values.
    samples, _, _ = read_wav(stego_path)

    return lsb_extract_samples(samples)


# ============================================================
# PHASE CODING
# ============================================================

def phase_capacity(samples):
    """
    Calculate maximum payload bytes using phase coding.
    """

    # Each complete segment stores one bit.
    number_of_segments = len(samples) // PHASE_SEGMENT_LENGTH

    # Reserve 32 segments for the 4-byte length header.
    # Remaining segments can store payload bits.
    return max(0, (number_of_segments - HEADER_BITS) // 8)


def phase_encode_bit(segment, bit):
    """
    Encode one bit by changing the phase of FFT bin 1.

    0 -> phase approximately 0 radians
    1 -> phase approximately pi radians
    """

    n = len(segment)

    # Hann window reduces spectral leakage at segment boundaries.
    window = np.hanning(n)

    # Convert the time-domain audio segment into the frequency domain.
    spectrum = np.fft.rfft(
        segment.astype(np.float64) * window
    )

    # Separate the magnitude and phase of each frequency bin.
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)

    # Avoid a zero magnitude at the selected frequency.
    if magnitude[1] < 1e-9:
        magnitude[1] = 1e-9

    # Store the bit by setting the phase of bin 1.
    phase[1] = np.pi if bit else 0.0

    # Reconstruct the complex spectrum using the modified phase.
    modified = magnitude * np.exp(1j * phase)

    # Convert the modified frequency representation back to audio.
    reconstructed = np.fft.irfft(
        modified,
        n=n
    )

    # Compensate for the window where its values are nonzero.
    # The threshold prevents division by extremely small values.
    window_sum = window.copy()
    window_sum[window_sum < 1e-6] = 1e-6

    reconstructed = reconstructed / window_sum

    # Keep values within the valid signed 16-bit PCM range.
    reconstructed = np.clip(
        reconstructed,
        -32768,
        32767
    )

    return reconstructed


def phase_decode_bit(segment):
    """
    Recover one bit from the phase of FFT bin 1.
    """

    n = len(segment)

    # Apply the same window used during encoding.
    window = np.hanning(n)

    # Transform the segment into the frequency domain.
    spectrum = np.fft.rfft(
        segment.astype(np.float64) * window
    )

    # Read the phase of the selected frequency bin.
    phase = np.angle(spectrum[1])

    # Measure circular distance from phase 0.
    distance_to_zero = abs(
        np.angle(np.exp(1j * phase))
    )

    # Measure circular distance from phase pi.
    distance_to_pi = abs(
        np.angle(np.exp(1j * (phase - np.pi)))
    )

    # Whichever reference phase is closer determines the bit.
    return 1 if distance_to_pi < distance_to_zero else 0


def phase_embed_samples(samples, data: bytes):
    """
    Hide data by encoding one bit in each fixed-length segment.
    """

    # Add the length header and convert the result into bits.
    payload = make_payload(data)
    bits = bytes_to_bits(payload)

    # Verify that enough complete audio segments are available.
    capacity = phase_capacity(samples)

    if len(data) > capacity:
        raise ValueError(
            f"Payload too large for phase coding. "
            f"Maximum payload: {capacity} bytes."
        )

    # Use floating point during FFT processing.
    output = samples.astype(np.float64).copy()

    # One segment is required for every header or payload bit.
    required_segments = len(bits)

    for bit_index in range(required_segments):

        # Identify the current segment boundaries.
        start = bit_index * PHASE_SEGMENT_LENGTH
        end = start + PHASE_SEGMENT_LENGTH

        segment = output[start:end]

        # Modify this segment to represent the current bit.
        encoded = phase_encode_bit(
            segment,
            bits[bit_index]
        )

        # Replace the original segment with the encoded version.
        output[start:end] = encoded

    # Clip and convert back to signed 16-bit audio samples.
    return np.clip(
        output,
        -32768,
        32767
    ).astype(np.int16)


def phase_extract_samples(samples):
    """
    Recover the hidden payload from phase-coded audio.
    """

    # Count the number of complete segments.
    number_of_segments = (
        len(samples) // PHASE_SEGMENT_LENGTH
    )

    # At least 32 segments are required for the header.
    if number_of_segments < HEADER_BITS:
        raise ValueError(
            "Audio is too short for phase coding."
        )

    header_bits = []

    # Decode the first 32 segments to recover the header.
    for i in range(HEADER_BITS):

        start = i * PHASE_SEGMENT_LENGTH
        end = start + PHASE_SEGMENT_LENGTH

        header_bits.append(
            phase_decode_bit(samples[start:end])
        )

    # Convert header bits to bytes and obtain payload length.
    header = bits_to_bytes(header_bits)

    length = int.from_bytes(
        header,
        byteorder="big"
    )

    # Required segments = 32 header bits + payload bits.
    required_bits = HEADER_BITS + length * 8

    # Reject messages that exceed the available segments.
    if required_bits > number_of_segments:
        raise ValueError(
            "No valid phase-coded message found or message is incomplete."
        )

    bits = []

    # Decode every header and payload segment.
    for i in range(required_bits):

        start = i * PHASE_SEGMENT_LENGTH
        end = start + PHASE_SEGMENT_LENGTH

        bits.append(
            phase_decode_bit(samples[start:end])
        )

    # Convert bits to bytes and remove the length header.
    raw = bits_to_bytes(bits)

    return parse_payload(raw)


def phase_embed(cover_path, output_path, data: bytes):
    """
    Embed data into a mono WAV file using phase coding.
    """

    samples, sample_rate, channels = read_wav(cover_path)

    # This implementation supports mono audio only.
    if channels != 1:
        raise ValueError(
            "Phase coding requires mono WAV input."
        )

    # Encode the payload in the audio samples.
    output = phase_embed_samples(
        samples,
        data
    )

    # Save the phase-modified audio as a WAV file.
    write_wav(
        output_path,
        output,
        sample_rate,
        channels
    )


def phase_extract(stego_path):
    """
    Extract data from a phase-coded WAV file.
    """

    samples, _, channels = read_wav(stego_path)

    # Enforce the mono audio requirement.
    if channels != 1:
        raise ValueError(
            "Phase coding requires mono WAV input."
        )

    return phase_extract_samples(samples)
