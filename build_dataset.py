import csv
import io
import random
import wave
from pathlib import Path

import numpy as np

from crypto_utils import encrypt_message
from stego import embed_payload, validate_wav, write_wav


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

COVER_DIR = BASE_DIR / "data" / "cover"

DATASET_DIR = BASE_DIR / "data" / "dataset"

CLIPS_DIR = DATASET_DIR / "clips"

LABELS_FILE = DATASET_DIR / "labels.csv"


# Use 500 source WAV files
MAX_SOURCE_FILES = 500

# Your audio is 8000 Hz speech.
# We create fixed 1-second samples.
CLIP_SECONDS = 1

RANDOM_SEED = 42

# Password is only used for generating training examples.
TRAINING_PASSWORD = "dataset-training-key"


# ============================================================
# READ WAV
# ============================================================

def read_wav(path):

    data = path.read_bytes()

    # Validate WAV.
    # This function raises an error if invalid.
    validate_wav(data)

    with wave.open(
        io.BytesIO(data),
        "rb"
    ) as wf:

        params = wf.getparams()

        frames = wf.readframes(
            wf.getnframes()
        )

    samples = np.frombuffer(
        frames,
        dtype="<i2"
    ).copy()

    return params, samples


# ============================================================
# CREATE WAV FROM SAMPLES
# ============================================================

def samples_to_wav(params, samples):

    samples = np.asarray(
        samples,
        dtype=np.int16
    )

    return write_wav(
        params,
        samples
    )


# ============================================================
# MAKE FIXED 1-SECOND CLIPS
# ============================================================

def make_clips(params, samples):

    channels = params.nchannels

    sample_rate = params.framerate

    samples_per_clip = (
        sample_rate
        * CLIP_SECONDS
        * channels
    )

    clips = []

    # --------------------------------------------------------
    # CASE 1: AUDIO IS SHORTER THAN 1 SECOND
    # --------------------------------------------------------

    if len(samples) < samples_per_clip:

        padded = np.zeros(
            samples_per_clip,
            dtype=np.int16
        )

        padded[:len(samples)] = samples

        clips.append(padded)

        return clips

    # --------------------------------------------------------
    # CASE 2: AUDIO IS 1 SECOND OR LONGER
    # --------------------------------------------------------

    number_of_clips = (
        len(samples)
        // samples_per_clip
    )

    for index in range(number_of_clips):

        start = (
            index
            * samples_per_clip
        )

        end = (
            start
            + samples_per_clip
        )

        clip = samples[
            start:end
        ]

        clips.append(
            clip.copy()
        )

    return clips


# ============================================================
# CREATE STEGO VERSION
# ============================================================

def create_stego_audio(
    clean_wav,
    message
):

    # Encrypt training message
    encrypted = encrypt_message(
        message,
        TRAINING_PASSWORD
    )

    # IMPORTANT:
    # Use LSB because your audio files are short.
    stego_wav = embed_payload(
        clean_wav,
        encrypted,
        method="lsb"
    )

    return stego_wav


# ============================================================
# SELECT 500 SOURCE FILES
# ============================================================

def select_source_files():

    all_files = sorted(
        COVER_DIR.glob("*.wav")
    )

    print()
    print(
        "Total WAV files available :",
        len(all_files)
    )

    if len(all_files) < MAX_SOURCE_FILES:

        raise RuntimeError(
            f"Only {len(all_files)} WAV files found. "
            f"Need at least {MAX_SOURCE_FILES}."
        )

    rng = random.Random(
        RANDOM_SEED
    )

    selected = rng.sample(
        all_files,
        MAX_SOURCE_FILES
    )

    return selected


# ============================================================
# TRAIN / TEST SOURCE SPLIT
# ============================================================

def create_source_split(source_files):

    files = list(source_files)

    rng = random.Random(
        RANDOM_SEED
    )

    rng.shuffle(files)

    train_count = int(
        len(files) * 0.80
    )

    train_files = set(
        files[:train_count]
    )

    test_files = set(
        files[train_count:]
    )

    return train_files, test_files


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("SECURE AUDIO ML DATASET BUILDER")
    print("=" * 70)

    # --------------------------------------------------------
    # CREATE DIRECTORIES
    # --------------------------------------------------------

    DATASET_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    CLIPS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # DELETE OLD DATASET
    # --------------------------------------------------------

    print()
    print("Cleaning old generated dataset...")

    for file in CLIPS_DIR.glob("*.wav"):
        file.unlink()

    if LABELS_FILE.exists():
        LABELS_FILE.unlink()

    print("Old dataset cleaned.")

    # --------------------------------------------------------
    # SELECT 500 FILES
    # --------------------------------------------------------

    source_files = select_source_files()

    print()
    print(
        "Source WAV files selected :",
        len(source_files)
    )

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    train_files, test_files = create_source_split(
        source_files
    )

    print(
        "Training source files     :",
        len(train_files)
    )

    print(
        "Testing source files      :",
        len(test_files)
    )

    # --------------------------------------------------------
    # CSV
    # --------------------------------------------------------

    with open(
        LABELS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as csv_file:

        writer = csv.writer(
            csv_file
        )

        writer.writerow(
            [
                "filename",
                "source_file",
                "split",
                "label",
                "method"
            ]
        )

        # ----------------------------------------------------
        # COUNTERS
        # ----------------------------------------------------

        successful_sources = 0

        failed_sources = 0

        padded_sources = 0

        total_records = 0

        clean_records = 0

        stego_records = 0

        train_records = 0

        train_clean = 0

        train_stego = 0

        test_records = 0

        test_clean = 0

        test_stego = 0

        # ----------------------------------------------------
        # PROCESS 500 SOURCE FILES
        # ----------------------------------------------------

        for source_number, source_path in enumerate(
            source_files,
            start=1
        ):

            print(
                f"\n[{source_number}/{len(source_files)}] "
                f"{source_path.name}"
            )

            try:

                # --------------------------------------------
                # READ SOURCE
                # --------------------------------------------

                params, samples = read_wav(
                    source_path
                )

                duration = (
                    len(samples)
                    / (
                        params.framerate
                        * params.nchannels
                    )
                )

                print(
                    f"  Duration : {duration:.3f} seconds"
                )

                # --------------------------------------------
                # SOURCE SPLIT
                # --------------------------------------------

                if source_path in train_files:

                    split = "train"

                else:

                    split = "test"

                # --------------------------------------------
                # MAKE 1-SECOND CLIPS
                # --------------------------------------------

                clips = make_clips(
                    params,
                    samples
                )

                # Track padded audio
                if (
                    len(samples)
                    <
                    params.framerate
                    * params.nchannels
                    * CLIP_SECONDS
                ):

                    padded_sources += 1

                    print(
                        "  Short audio -> padded to 1 second"
                    )

                print(
                    "  Clips created :",
                    len(clips)
                )

                # --------------------------------------------
                # PROCESS CLIPS
                # --------------------------------------------

                for clip_number, clip in enumerate(
                    clips
                ):

                    # ----------------------------------------
                    # CLEAN WAV
                    # ----------------------------------------

                    clean_wav = samples_to_wav(
                        params,
                        clip
                    )

                    base_name = (
                        f"{source_number:04d}_"
                        f"{clip_number:04d}"
                    )

                    clean_filename = (
                        f"{base_name}_clean.wav"
                    )

                    clean_path = (
                        CLIPS_DIR
                        / clean_filename
                    )

                    clean_path.write_bytes(
                        clean_wav
                    )

                    # Label 0
                    writer.writerow(
                        [
                            clean_filename,
                            source_path.name,
                            split,
                            0,
                            "none"
                        ]
                    )

                    total_records += 1
                    clean_records += 1

                    if split == "train":

                        train_records += 1
                        train_clean += 1

                    else:

                        test_records += 1
                        test_clean += 1

                    # ----------------------------------------
                    # STEGO WAV
                    # ----------------------------------------

                    message = (
                        f"TRAINING_MESSAGE_"
                        f"{source_number:04d}_"
                        f"{clip_number:04d}"
                    )

                    stego_wav = create_stego_audio(
                        clean_wav,
                        message
                    )

                    stego_filename = (
                        f"{base_name}_stego.wav"
                    )

                    stego_path = (
                        CLIPS_DIR
                        / stego_filename
                    )

                    stego_path.write_bytes(
                        stego_wav
                    )

                    # Label 1
                    writer.writerow(
                        [
                            stego_filename,
                            source_path.name,
                            split,
                            1,
                            "lsb"
                        ]
                    )

                    total_records += 1
                    stego_records += 1

                    if split == "train":

                        train_records += 1
                        train_stego += 1

                    else:

                        test_records += 1
                        test_stego += 1

                successful_sources += 1

                print(
                    "  STATUS : SUCCESS"
                )

            except Exception as error:

                failed_sources += 1

                print(
                    "  STATUS : FAILED"
                )

                print(
                    "  ERROR  :",
                    repr(error)
                )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    print()
    print("=" * 70)
    print("DATASET GENERATION COMPLETE")
    print("=" * 70)

    print()
    print("SOURCE FILES")
    print("-" * 70)

    print(
        "Selected                  :",
        len(source_files)
    )

    print(
        "Successfully processed    :",
        successful_sources
    )

    print(
        "Padded short sources      :",
        padded_sources
    )

    print(
        "Failed/skipped sources    :",
        failed_sources
    )

    print()
    print("RECORDS")
    print("-" * 70)

    print(
        "Total records             :",
        total_records
    )

    print(
        "Clean records             :",
        clean_records
    )

    print(
        "Stego records             :",
        stego_records
    )

    print()
    print("TRAINING")
    print("-" * 70)

    print(
        "Training records          :",
        train_records
    )

    print(
        "Training clean            :",
        train_clean
    )

    print(
        "Training stego            :",
        train_stego
    )

    print()
    print("TESTING")
    print("-" * 70)

    print(
        "Testing records           :",
        test_records
    )

    print(
        "Testing clean             :",
        test_clean
    )

    print(
        "Testing stego             :",
        test_stego
    )

    print()
    print("DATASET CLIPS")
    print("-" * 70)

    print(
        CLIPS_DIR.resolve()
    )

    print()
    print("LABELS FILE")
    print("-" * 70)

    print(
        LABELS_FILE.resolve()
    )

    print()
    print("LABEL MEANING")
    print("0 = Cover / Clean audio")
    print("1 = Stego audio")

    print()
    print("=" * 70)

    if total_records == 0:

        print(
            "WARNING: No records were generated."
        )

    else:

        print(
            "SUCCESS: Dataset is ready for ML training."
        )

    print("=" * 70)


if __name__ == "__main__":
    main()