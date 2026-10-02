from pathlib import Path

# Project root
BASE_DIR = Path(__file__).resolve().parent

# Directories
DATA_DIR = BASE_DIR / "data"
COVER_DIR = DATA_DIR / "cover"
DATASET_DIR = DATA_DIR / "dataset"
CLIPS_DIR = DATASET_DIR / "clips"
MODELS_DIR = BASE_DIR / "models"

# Dataset files
LABELS_FILE = DATASET_DIR / "labels.csv"

# Model files
RF_MODEL_FILE = MODELS_DIR / "random_forest.joblib"
CNN_MODEL_FILE = MODELS_DIR / "cnn.keras"

# Cryptography
PBKDF2_ITERATIONS = 200_000
SALT_SIZE = 16
NONCE_SIZE = 12
KEY_SIZE = 32

# Audio
SAMPLE_RATE = 16_000
CLIP_SECONDS = 2
CLIP_SAMPLES = SAMPLE_RATE * CLIP_SECONDS

# Phase coding
PHASE_SEGMENT_LENGTH = 1024

# CNN spectrogram
N_FFT = 512
HOP_LENGTH = 256

# Dataset
DEFAULT_FILL_RATIO = 0.30

# Create required directories
for directory in [
    COVER_DIR,
    DATASET_DIR,
    CLIPS_DIR,
    MODELS_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)