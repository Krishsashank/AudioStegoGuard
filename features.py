# features.py
from io import BytesIO
import matplotlib
matplotlib.use("Agg")

import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
# ============================================================
# AUDIO LOADING
# ============================================================

def load_audio(audio_bytes):
    """
    Load WAV audio as floating-point audio for spectral/MFCC features.
    """
    y, sr = librosa.load(
        BytesIO(audio_bytes),
        sr=None,
        mono=True
    )

    if len(y) == 0:
        raise ValueError("Audio contains no samples.")

    return y.astype(np.float32), int(sr)


def load_integer_samples(audio_bytes):
    """
    Load original integer PCM samples.

    IMPORTANT:
    LSB features must use the original integer samples.
    """
    import wave

    with wave.open(BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        n_frames = wf.getnframes()

        if sample_width != 2:
            raise ValueError("Only 16-bit PCM WAV files are supported.")

        raw = wf.readframes(n_frames)

    samples = np.frombuffer(
        raw,
        dtype=np.int16
    ).astype(np.int64)

    if channels > 1:
        samples = samples.reshape(-1, channels)

        # Flatten interleaved samples for LSB analysis
        samples = samples.reshape(-1)

    return samples


# ============================================================
# LSB FEATURES
# ============================================================

def get_lsb_bits(samples):
    """
    Extract LSB bits from original integer PCM samples.
    """
    samples = np.asarray(samples, dtype=np.int64)

    bits = (samples & 1).astype(np.uint8)

    return bits


def lsb_ones_ratio(samples):
    """
    Ratio of 1s in the LSB sequence.
    """
    bits = get_lsb_bits(samples)

    if len(bits) == 0:
        return 0.0

    return float(np.mean(bits))


def lsb_autocorrelation(samples):
    """
    LSB autocorrelation at lag 1.
    """
    bits = get_lsb_bits(samples).astype(np.float64)

    if len(bits) < 2:
        return 0.0

    x = bits[:-1]
    y = bits[1:]

    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0

    return float(np.corrcoef(x, y)[0, 1])


def chi_square_lsb(samples):
    """
    Simple chi-square statistic for even/odd sample distribution.

    LSB 0 -> even
    LSB 1 -> odd
    """
    samples = np.asarray(samples, dtype=np.int64)

    if len(samples) == 0:
        return 0.0

    even = np.sum((samples & 1) == 0)
    odd = np.sum((samples & 1) == 1)

    total = even + odd

    expected = total / 2.0

    if expected == 0:
        return 0.0

    chi = ((even - expected) ** 2 / expected) + \
          ((odd - expected) ** 2 / expected)

    return float(chi)


def lsb_transition_rate(samples):
    """
    Percentage of times consecutive LSB bits change.

    Cover audio often has stronger local structure.
    LSB embedding can make the sequence more random.
    """
    bits = get_lsb_bits(samples)

    if len(bits) < 2:
        return 0.0

    transitions = np.sum(bits[1:] != bits[:-1])

    return float(transitions / (len(bits) - 1))


def lsb_entropy(samples):
    """
    Shannon entropy of the LSB sequence.
    """
    bits = get_lsb_bits(samples)

    if len(bits) == 0:
        return 0.0

    p0 = np.mean(bits == 0)
    p1 = np.mean(bits == 1)

    entropy = 0.0

    if p0 > 0:
        entropy -= p0 * np.log2(p0)

    if p1 > 0:
        entropy -= p1 * np.log2(p1)

    return float(entropy)


def lsb_pair_features(samples):
    """
    Probability of:

    00
    01
    10
    11
    """
    bits = get_lsb_bits(samples)

    if len(bits) < 2:
        return 0.0, 0.0, 0.0, 0.0

    first = bits[:-1]
    second = bits[1:]

    p00 = np.mean((first == 0) & (second == 0))
    p01 = np.mean((first == 0) & (second == 1))
    p10 = np.mean((first == 1) & (second == 0))
    p11 = np.mean((first == 1) & (second == 1))

    return (
        float(p00),
        float(p01),
        float(p10),
        float(p11),
    )


def lsb_run_features(samples):
    """
    Analyze consecutive runs of identical LSB bits.

    Returns:
        mean run length
        standard deviation of run length
        maximum run length
    """
    bits = get_lsb_bits(samples)

    if len(bits) == 0:
        return 0.0, 0.0, 0.0

    changes = np.where(bits[1:] != bits[:-1])[0] + 1

    boundaries = np.concatenate(
        ([0], changes, [len(bits)])
    )

    run_lengths = np.diff(boundaries).astype(np.float64)

    return (
        float(np.mean(run_lengths)),
        float(np.std(run_lengths)),
        float(np.max(run_lengths)),
    )


# ============================================================
# SAMPLE STATISTICS
# ============================================================

def sample_statistics(samples):
    """
    Statistics of original PCM samples.
    """
    samples = np.asarray(samples, dtype=np.float64)

    if len(samples) == 0:
        return 0.0, 0.0, 0.0, 0.0

    mean = np.mean(samples)
    std = np.std(samples)

    if std == 0:
        skewness = 0.0
        kurtosis = 0.0

    else:
        normalized = (samples - mean) / std

        skewness = np.mean(normalized ** 3)

        kurtosis = np.mean(normalized ** 4)

    return (
        float(mean),
        float(std),
        float(skewness),
        float(kurtosis),
    )


def even_odd_statistics(samples):
    """
    Compare even and odd PCM sample statistics.
    """
    samples = np.asarray(samples, dtype=np.int64)

    even = samples[(samples & 1) == 0]
    odd = samples[(samples & 1) == 1]

    even_mean = np.mean(even) if len(even) else 0.0
    odd_mean = np.mean(odd) if len(odd) else 0.0

    even_std = np.std(even) if len(even) else 0.0
    odd_std = np.std(odd) if len(odd) else 0.0

    mean_difference = abs(even_mean - odd_mean)
    std_difference = abs(even_std - odd_std)

    return (
        float(mean_difference),
        float(std_difference),
    )


# ============================================================
# SAMPLE DIFFERENCE FEATURES
# ============================================================

def difference_features(samples):
    """
    Analyze differences between consecutive PCM samples.
    """
    samples = np.asarray(samples, dtype=np.float64)

    if len(samples) < 2:
        return 0.0, 0.0, 0.0, 0.0

    diff = np.diff(samples)

    abs_diff = np.abs(diff)

    mean_diff = np.mean(abs_diff)
    std_diff = np.std(abs_diff)
    max_diff = np.max(abs_diff)

    # Fraction of very small changes
    small_changes = np.mean(abs_diff <= 1)

    return (
        float(mean_diff),
        float(std_diff),
        float(max_diff),
        float(small_changes),
    )


# ============================================================
# MFCC
# ============================================================

def mfcc_features(y, sr):
    """
    MFCC mean and standard deviation.
    """
    mfcc = librosa.feature.mfcc(
        y=y,
        sr=sr,
        n_mfcc=13
    )

    mean_value = np.mean(mfcc)
    std_value = np.std(mfcc)

    return (
        float(mean_value),
        float(std_value)
    )


# ============================================================
# SPECTRAL FEATURES
# ============================================================

def spectral_centroid(y, sr):
    value = librosa.feature.spectral_centroid(
        y=y,
        sr=sr
    )

    return float(np.mean(value))


def spectral_flatness(y):
    value = librosa.feature.spectral_flatness(
        y=y
    )

    return float(np.mean(value))


def zero_crossing_rate(y):
    value = librosa.feature.zero_crossing_rate(
        y
    )

    return float(np.mean(value))


def high_frequency_energy_ratio(y, sr):
    """
    Ratio of high-frequency energy to total energy.
    """
    stft = np.abs(
        librosa.stft(y)
    )

    frequencies = librosa.fft_frequencies(
        sr=sr
    )

    total_energy = np.sum(stft ** 2)

    if total_energy == 0:
        return 0.0

    high_frequency_energy = np.sum(
        stft[frequencies > sr * 0.25] ** 2
    )

    return float(
        high_frequency_energy / total_energy
    )


# ============================================================
# RANDOM FOREST FEATURE EXTRACTION
# ============================================================

def extract_rf_features(audio_bytes):
    """
    Extract all Random Forest features.

    Returns:
        feature_vector
        feature_names
    """

    # Original integer PCM
    integer_samples = load_integer_samples(audio_bytes)

    # Floating point audio
    y, sr = load_audio(audio_bytes)

    features = []
    feature_names = []

    # --------------------------------------------------------
    # LSB FEATURES
    # --------------------------------------------------------

    features.append(lsb_ones_ratio(integer_samples))
    feature_names.append("lsb_ones_ratio")

    features.append(lsb_autocorrelation(integer_samples))
    feature_names.append("lsb_autocorrelation")

    features.append(chi_square_lsb(integer_samples))
    feature_names.append("chi_square_lsb")

    features.append(lsb_transition_rate(integer_samples))
    feature_names.append("lsb_transition_rate")

    features.append(lsb_entropy(integer_samples))
    feature_names.append("lsb_entropy")

    p00, p01, p10, p11 = lsb_pair_features(
        integer_samples
    )

    features.extend([
        p00,
        p01,
        p10,
        p11
    ])

    feature_names.extend([
        "lsb_pair_00",
        "lsb_pair_01",
        "lsb_pair_10",
        "lsb_pair_11"
    ])

    run_mean, run_std, run_max = lsb_run_features(
        integer_samples
    )

    features.extend([
        run_mean,
        run_std,
        run_max
    ])

    feature_names.extend([
        "lsb_run_mean",
        "lsb_run_std",
        "lsb_run_max"
    ])

    # --------------------------------------------------------
    # SAMPLE FEATURES
    # --------------------------------------------------------

    sample_mean, sample_std, sample_skew, sample_kurtosis = \
        sample_statistics(integer_samples)

    features.extend([
        sample_mean,
        sample_std,
        sample_skew,
        sample_kurtosis
    ])

    feature_names.extend([
        "sample_mean",
        "sample_std",
        "sample_skew",
        "sample_kurtosis"
    ])

    even_odd_mean_diff, even_odd_std_diff = \
        even_odd_statistics(integer_samples)

    features.extend([
        even_odd_mean_diff,
        even_odd_std_diff
    ])

    feature_names.extend([
        "even_odd_mean_difference",
        "even_odd_std_difference"
    ])

    # --------------------------------------------------------
    # SAMPLE DIFFERENCE FEATURES
    # --------------------------------------------------------

    mean_diff, std_diff, max_diff, small_change_ratio = \
        difference_features(integer_samples)

    features.extend([
        mean_diff,
        std_diff,
        max_diff,
        small_change_ratio
    ])

    feature_names.extend([
        "sample_difference_mean",
        "sample_difference_std",
        "sample_difference_max",
        "small_sample_difference_ratio"
    ])

    # --------------------------------------------------------
    # MFCC
    # --------------------------------------------------------

    mfcc_mean, mfcc_std = mfcc_features(
        y,
        sr
    )

    features.extend([
        mfcc_mean,
        mfcc_std
    ])

    feature_names.extend([
        "mfcc_mean",
        "mfcc_std"
    ])

    # --------------------------------------------------------
    # SPECTRAL FEATURES
    # --------------------------------------------------------

    features.append(
        spectral_centroid(y, sr)
    )

    feature_names.append(
        "spectral_centroid"
    )

    features.append(
        spectral_flatness(y)
    )

    feature_names.append(
        "spectral_flatness"
    )

    features.append(
        zero_crossing_rate(y)
    )

    feature_names.append(
        "zero_crossing_rate"
    )

    features.append(
        high_frequency_energy_ratio(y, sr)
    )

    feature_names.append(
        "high_frequency_energy_ratio"
    )

    # --------------------------------------------------------
    # FINAL ARRAY
    # --------------------------------------------------------

    feature_vector = np.asarray(
        features,
        dtype=np.float64
    )

    return feature_vector, feature_names


# ============================================================
# CNN INPUT
# ============================================================

def make_cnn_input(audio_bytes):
    """
    Create a 128 x 128 log-mel spectrogram.

    Output:
        shape = (1, 128, 128, 1)
    """

    y, sr = load_audio(audio_bytes)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        n_fft=1024,
        hop_length=256
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    log_mel = resize_spectrogram(
        log_mel,
        128,
        128
    )

    minimum = np.min(log_mel)
    maximum = np.max(log_mel)

    if maximum - minimum > 0:
        log_mel = (
            log_mel - minimum
        ) / (
            maximum - minimum
        )
    else:
        log_mel = np.zeros_like(
            log_mel
        )

    return log_mel.astype(
        np.float32
    )[np.newaxis, :, :, np.newaxis]


# ============================================================
# SPECTROGRAM RESIZE
# ============================================================

def resize_spectrogram(
    spectrogram,
    target_height,
    target_width
):
    """
    Resize spectrogram using librosa.
    """

    return librosa.util.fix_length(
        spectrogram,
        size=target_width,
        axis=1
    )[:target_height, :]


# ============================================================
# SPECTROGRAM PNG
# ============================================================

def make_spectrogram_png(audio_bytes):
    """
    Generate spectrogram PNG for the web UI.
    """

    y, sr = load_audio(audio_bytes)

    mel = librosa.feature.melspectrogram(
        y=y,
        sr=sr,
        n_mels=128,
        n_fft=1024,
        hop_length=256
    )

    log_mel = librosa.power_to_db(
        mel,
        ref=np.max
    )

    figure = plt.figure(
        figsize=(8, 4)
    )

    librosa.display.specshow(
        log_mel,
        sr=sr,
        hop_length=256,
        x_axis="time",
        y_axis="mel"
    )

    plt.colorbar(
        format="%+2.0f dB"
    )

    plt.title(
        "Audio Mel Spectrogram"
    )

    plt.tight_layout()

    output = BytesIO()

    figure.savefig(
        output,
        format="png",
        dpi=120
    )

    plt.close(
        figure
    )

    output.seek(0)

    return output.read()


# ============================================================
# FEATURE DICTIONARY
# ============================================================

def extract_rf_feature_dict(audio_bytes):
    """
    Return RF features as a dictionary.
    Useful for debugging and displaying features.
    """

    vector, names = extract_rf_features(
        audio_bytes
    )

    return dict(
        zip(
            names,
            vector.tolist()
        )
    )



def make_lsb_cnn_input(audio_bytes):
    """
    Create a CNN input from the LSBs of the first 624 PCM samples.
    Output shape: (1, 128, 128, 1)
    """

    samples = load_integer_samples(audio_bytes)

    region_size = min(624, len(samples))
    samples = samples[:region_size]

    bits = (samples & 1).astype(np.float32)

    # Arrange the actual bits in the beginning of the image.
    # Keep unused positions at zero after normalization.
    target_size = 128 * 128
    image = np.zeros(target_size, dtype=np.float32)

    image[:len(bits)] = bits * 2.0 - 1.0

    image = image.reshape(128, 128)

    return image[np.newaxis, :, :, np.newaxis]
