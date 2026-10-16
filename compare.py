import argparse
import csv

import joblib
import librosa
import numpy as np
import tensorflow as tf

from sklearn.metrics import accuracy_score

from config import (
    BASE_DIR,
    LABELS_FILE,
    RF_MODEL_FILE,
    CNN_MODEL_FILE,
    SAMPLE_RATE,
    CLIP_SECONDS
)

from audio_utils import read_wav
from features import extract_features


def split_into_clips(samples):
    """
    Split audio into 2-second clips.
    """

    clip_size = (
        SAMPLE_RATE * CLIP_SECONDS
    )

    clips = []

    for start in range(
        0,
        len(samples) - clip_size + 1,
        clip_size
    ):
        clips.append(
            samples[
                start:start + clip_size
            ]
        )

    return clips


def cnn_spectrogram(samples):
    """
    Convert a clip to the CNN input format.
    """

    y = samples.astype(
        np.float32
    ) / 32768.0

    stft = librosa.stft(
        y,
        n_fft=512,
        hop_length=256
    )

    power = np.abs(stft) ** 2

    log_power = librosa.power_to_db(
        power,
        ref=np.max
    )

    minimum = np.min(log_power)
    maximum = np.max(log_power)

    if maximum - minimum < 1e-12:
        scaled = np.zeros_like(
            log_power,
            dtype=np.float32
        )
    else:
        scaled = (
            (log_power - minimum)
            / (maximum - minimum)
        )

    return scaled[..., np.newaxis].astype(
        np.float32
    )


def predict_wav(wav_path):
    """
    Predict whether a WAV contains hidden data.
    """

    rf = joblib.load(
        RF_MODEL_FILE
    )

    cnn = tf.keras.models.load_model(
        CNN_MODEL_FILE
    )

    samples, sr, channels = read_wav(
        wav_path
    )

    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz WAV."
        )

    if channels != 1:
        raise ValueError(
            "Comparison requires mono WAV."
        )

    clips = split_into_clips(
        samples
    )

    if not clips:
        raise ValueError(
            "WAV does not contain a complete 2-second clip."
        )

    rf_predictions = []
    cnn_predictions = []

    cnn_inputs = []

    for clip in clips:

        rf_features = extract_features(
            clip,
            sr
        )

        rf_prediction = rf.predict(
            [rf_features]
        )[0]

        rf_predictions.append(
            int(rf_prediction)
        )

        cnn_inputs.append(
            cnn_spectrogram(clip)
        )

    cnn_inputs = np.asarray(
        cnn_inputs,
        dtype=np.float32
    )

    cnn_probabilities = cnn.predict(
        cnn_inputs,
        verbose=0
    ).reshape(-1)

    cnn_predictions = (
        cnn_probabilities >= 0.5
    ).astype(int)

    rf_score = float(
        np.mean(rf_predictions)
    )

    cnn_score = float(
        np.mean(cnn_predictions)
    )

    rf_result = (
        "STEGO"
        if rf_score >= 0.5
        else "COVER"
    )

    cnn_result = (
        "STEGO"
        if cnn_score >= 0.5
        else "COVER"
    )

    print()
    print("========== MODEL COMPARISON ==========")

    print(
        f"Number of 2-second clips: {len(clips)}"
    )

    print(
        f"Random Forest: {rf_result}"
    )

    print(
        f"Random Forest stego ratio: {rf_score:.3f}"
    )

    print(
        f"CNN: {cnn_result}"
    )

    print(
        f"CNN stego ratio: {cnn_score:.3f}"
    )

    print(
        f"Models agree: {rf_result == cnn_result}"
    )

    print("=======================================")


def evaluate_models():
    """
    Evaluate RF and CNN on the test split.
    """

    rf = joblib.load(
        RF_MODEL_FILE
    )

    cnn = tf.keras.models.load_model(
        CNN_MODEL_FILE
    )

    y_true = []
    rf_predictions = []
    cnn_predictions = []

    cnn_inputs = []

    with open(
        LABELS_FILE,
        "r",
        encoding="utf-8"
    ) as csv_file:

        reader = csv.DictReader(
            csv_file
        )

        for row in reader:

            if row["split"] != "test":
                continue

            path = BASE_DIR / row["path"]

            samples, sr, channels = read_wav(
                path
            )

            rf_features = extract_features(
                samples,
                sr
            )

            rf_prediction = rf.predict(
                [rf_features]
            )[0]

            cnn_inputs.append(
                cnn_spectrogram(samples)
            )

            y_true.append(
                int(row["label"])
            )

            rf_predictions.append(
                int(rf_prediction)
            )

    cnn_inputs = np.asarray(
        cnn_inputs,
        dtype=np.float32
    )

    cnn_predictions = (
        cnn.predict(
            cnn_inputs,
            verbose=0
        ).reshape(-1) >= 0.5
    ).astype(int)

    rf_accuracy = accuracy_score(
        y_true,
        rf_predictions
    )

    cnn_accuracy = accuracy_score(
        y_true,
        cnn_predictions
    )

    agreement = np.mean(
        np.asarray(rf_predictions)
        ==
        np.asarray(cnn_predictions)
    )

    print()
    print("========== TEST EVALUATION ==========")

    print(
        f"Random Forest accuracy: "
        f"{rf_accuracy:.4f}"
    )

    print(
        f"CNN accuracy: "
        f"{cnn_accuracy:.4f}"
    )

    print(
        f"Model agreement rate: "
        f"{agreement:.4f}"
    )

    print("======================================")


def main():
    parser = argparse.ArgumentParser(
        description="Compare RF and CNN steganalysis models."
    )

    parser.add_argument(
        "--wav",
        help="Predict a WAV file."
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate both models on test data."
    )

    args = parser.parse_args()

    if args.wav:
        predict_wav(
            args.wav
        )

    elif args.evaluate:
        evaluate_models()

    else:
        parser.error(
            "Use either --wav FILE or --evaluate."
        )


if __name__ == "__main__":
    main()