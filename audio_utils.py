import wave
import numpy as np


def read_wav(path):
    """
    Read a 16-bit PCM WAV file.

    Returns:
        samples: numpy int16 array
        sample_rate: integer
        channels: integer
    """

    with wave.open(str(path), "rb") as wav:
        channels = wav.getnchannels()
        sample_width = wav.getsampwidth()
        sample_rate = wav.getframerate()
        frame_count = wav.getnframes()

        if sample_width != 2:
            raise ValueError(
                "Only 16-bit PCM WAV files are supported."
            )

        raw = wav.readframes(frame_count)

    samples = np.frombuffer(
        raw,
        dtype=np.int16
    ).copy()

    return samples, sample_rate, channels


def write_wav(path, samples, sample_rate, channels=1):
    """
    Write an int16 numpy array as a PCM WAV file.
    """

    samples = np.asarray(samples, dtype=np.int16)

    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())


def make_mono(samples, channels):
    """
    Convert interleaved audio to mono by averaging channels.
    """

    if channels == 1:
        return samples

    if len(samples) % channels != 0:
        raise ValueError("Invalid multichannel WAV data.")

    reshaped = samples.reshape(-1, channels)

    mono = np.mean(
        reshaped.astype(np.float64),
        axis=1
    )

    return np.clip(
        mono,
        -32768,
        32767
    ).astype(np.int16)