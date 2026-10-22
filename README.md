# AudioStegoGuard

**AES-256-GCM Encrypted Audio Steganography with Random Forest and CNN Steganalysis**

AudioStegoGuard is an end-to-end secure audio communication and steganalysis framework developed at the Department of Computer Science and Engineering, Amrita School of Computing, Amrita Vishwa Vidyapeetham (Amaravati). The system combines authenticated symmetric encryption (AES-256-GCM with PBKDF2-HMAC-SHA256 key derivation), two audio steganography schemes (LSB substitution and FFT phase coding) for 16-bit PCM WAV files, and machine-learning steganalysis using both a 28-feature Random Forest classifier and a Convolutional Neural Network (CNN).

**Project Team (The Matrix):** M. Krish Sashank, M. Mahamad  
**Project Guide:** Dr. T. Bidyapati

---

## Table of Contents

- [Architecture](#architecture)
- [Core Components](#core-components)
- [Dataset and Experimental Setup](#dataset-and-experimental-setup)
- [Embedding Capacity](#embedding-capacity)
- [Qualitative Analysis](#qualitative-analysis)
- [Quantitative Steganalysis Results](#quantitative-steganalysis-results)
- [Security Model and Limitations](#security-model-and-limitations)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [References](#references)

---

## Architecture

The sender encrypts a plaintext message with AES-256-GCM, packages the cryptographic metadata (`SAC1` magic bytes, salt, nonce, ciphertext, and authentication tag), and embeds the payload into a 16-bit PCM WAV carrier via LSB substitution or phase coding. On the receiving end, the hidden payload is extracted and authenticated before decryption. Independently, the steganalysis pipeline evaluates whether cover and stego audio clips can be distinguished statistically or structurally.

![System Architecture of AudioStegoGuard](docs/images/system_architecture.png)

---

## Core Components

### 1. Authenticated Encryption (`crypto_utils.py`)
- **Key Derivation:** PBKDF2-HMAC-SHA256 with 200,000 iterations and a random 16-byte salt derives a 256-bit key from the user password.
- **Authenticated Encryption:** AES-256-GCM encrypts the UTF-8 message using a random 12-byte nonce and appends a 16-byte authentication tag.
- **Framing Overhead:** In the web and dataset pipeline (`stego.py`), each packaged payload uses a 4-byte length header plus 48 bytes of framing/cryptographic overhead (`4-byte MAGIC "SAC1" + 16-byte salt + 12-byte nonce + 16-byte GCM tag`).
- **Tamper Resistance:** Decryption rejects any payload whose authentication tag fails verification, preventing corrupted or forged payloads from being accepted.

### 2. Audio Steganography (`stego.py`, `steganography.py`)
- **LSB Substitution:** Writes payload bits sequentially into the least significant bit of 16-bit signed PCM audio samples (`1 bit per sample`).
- **Phase Coding:** Divides mono PCM audio into fixed-size blocks (`512` samples in `stego.py` using FFT carrier bins `8..23` for 16 bits per segment; `1024` samples per bit in `steganography.py`), modifies bin phases via `rfft`/`irfft` with Hann windowing, and reconstructs the time-domain signal.

### 3. Machine-Learning Steganalysis (`features.py`, `train_rf.py`, `train_cnn.py`)
- **Random Forest Classifier (`models/random_forest.joblib`):** 800-tree ensemble trained on 28 engineered features per clip:
  - *LSB statistics:* `lsb_ones_ratio`, `lsb_autocorrelation`, `chi_square_lsb`, `lsb_transition_rate`, `lsb_entropy`, pair probabilities (`00`, `01`, `10`, `11`), and run-length statistics (`mean`, `std`, `max`).
  - *PCM sample & difference statistics:* sample `mean`, `std`, `skew`, `kurtosis`; even/odd sample mean and std differences; consecutive sample difference `mean`, `std`, `max`, and small-change ratio (`|diff| <= 1`).
  - *Spectral & cepstral features:* 13-band MFCC `mean` and `std`, spectral centroid, spectral flatness, zero-crossing rate, and high-frequency energy ratio.
- **Convolutional Neural Network (`models/cnn.keras`):** 4-block 2D CNN (`16 -> 32 -> 64 -> 128` filters with `3x3` kernels, ReLU, MaxPooling2D, GlobalAveragePooling2D, Dense(64), Dropout(0.3), Sigmoid output) operating on `(128, 128, 1)` normalized input tensors (`make_lsb_cnn_input` in `train_cnn.py` and log-power Mel spectrograms for spectral visualization in `features.py`).

### 4. Web Interface and CLI (`app.py`, `sender.py`, `receiver.py`, `compare.py`)
- **Flask Web App (`app.py`):** Provides `/api/hide`, `/api/extract`, `/api/detect`, and `/api/health` endpoints with a 20 MB upload cap, strict WAV validation, and security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`).
- **CLI Utilities:** `sender.py` and `receiver.py` support standalone LSB and phase-coding embedding/extraction; `compare.py` runs side-by-side Random Forest and CNN evaluation on WAV files.

---

## Dataset and Experimental Setup

The steganalysis benchmark dataset (`build_dataset.py`, `data/dataset/labels.csv`) was built from 500 mono speech WAV recordings sampled at 8,000 Hz. Each source recording produced one 1-second cover clip (zero-padded if shorter than 1 second) and one matching LSB-embedded stego clip. Train/test splitting was performed at the source-file level (80% train / 20% test) to prevent speaker or recording leakage across splits.

| Property | Value |
| --- | --- |
| Source speech WAV files | 500 |
| Sampling rate | 8,000 Hz |
| Clip duration | 1 second (8,000 samples) |
| Cover clips (label `0`) | 500 |
| Stego clips (label `1`) | 500 |
| Total clips | 1,000 |
| Training split (80%) | 800 clips |
| Testing split (20%) | 200 clips |

---

## Embedding Capacity

For mono 16-bit PCM audio at 8,000 Hz with a 32-bit length header (4 bytes) and 48 bytes of cryptographic/framing overhead (`stego.py`), maximum plaintext capacity scales with duration as follows:

| Audio Length | Samples (8 kHz) | LSB Max Message | Phase Coding Max Message |
| --- | --- | --- | --- |
| 1 s | 8,000 | 948 B | 0 B |
| 5 s | 40,000 | 4,948 B | 104 B |
| 10 s | 80,000 | 9,948 B | 260 B |
| 30 s | 240,000 | 29,948 B | 884 B |

LSB embedding stores 1 bit in every audio sample, yielding substantially higher capacity than segment-based phase coding (`512` samples per 16-bit segment), which requires longer audio carriers before accommodating the 52-byte combined header and cryptographic overhead.

---

## Qualitative Analysis

Time-domain waveforms and log-power Mel spectrograms of paired cover and LSB stego clips remain visually indistinguishable at a glance because LSB modification changes sample amplitudes by at most 1 quantization step (`+-1` out of `[-32768, 32767]`).

![Cover vs Stego Audio Waveforms](docs/images/waveform_comparison.png)

![Log-Power Mel Spectrogram Comparison](docs/images/mel_spectrogram_comparison.png)

Because visual inspection of waveforms and spectrograms does not reliably reveal low-amplitude steganographic noise, automated statistical and neural steganalysis models are necessary.

---

## Quantitative Steganalysis Results

Both classifiers were evaluated on the held-out 200-clip test set (100 cover, 100 stego):

| Metric | Random Forest | CNN |
| --- | --- | --- |
| Accuracy | 61.00% | 93.50% |
| Precision | 60.19% | 89.19% |
| Recall | 65.00% | 99.00% |
| F1-score | 62.50% | 93.84% |

![Model Performance Comparison](docs/images/model_comparison_table.png)

### Random Forest Feature Importance

Gini importance scores from the 28-feature Random Forest model show that bit-level structural features (`lsb_run_std`, `even_odd_mean_difference`, `lsb_autocorrelation`, `lsb_pair_11`) contribute most strongly to separating cover and stego clips, supplemented by sample distribution and spectral statistics.

![Random Forest Feature Importance](docs/images/rf_feature_importance.png)

### CNN Training Curves and Confusion Matrices

The CNN converges steadily across epochs, achieving 99.00% stego recall (`99/100` stego clips detected, `1` false negative, `12` false positives) compared to the Random Forest's `65/100` stego recall (`35` false negatives, `43` false positives).

![CNN Training and Validation Curves](docs/images/cnn_training_curves.png)

![Confusion Matrices for Random Forest and CNN](docs/images/confusion_matrices.png)

---

## Security Model and Limitations

- **Confidentiality & Integrity:** Provided by AES-256-GCM with fresh random 16-byte salts and 12-byte nonces per encryption. Any modification to the stego payload causes GCM tag verification to fail before plaintext is accepted.
- **Carrier Format Requirement:** Only lossless 16-bit PCM WAV files are supported. Lossy compression (such as MP3 or AAC) or resampling destroys LSB and phase-coded payloads.
- **Steganographic Detectability:** Encryption hides message contents, while steganography conceals transmission presence. As demonstrated by the 93.50% CNN test accuracy, sample-domain LSB embedding leaves detectable statistical footprints against trained steganalysis models.

---

## Project Structure

```text
secure_audio_stego/
├── app.py                  # Flask web application and REST API (/api/hide, /api/extract, /api/detect)
├── config.py               # Shared paths, cryptographic, audio, and model hyperparameters
├── crypto_utils.py         # PBKDF2-HMAC-SHA256 key derivation and AES-256-GCM encrypt/decrypt
├── stego.py                # Framed LSB and FFT phase coding (SAC1 header + capacity calculation)
├── steganography.py        # Standalone LSB and phase-coding functions for CLI usage
├── audio_utils.py          # 16-bit PCM WAV I/O and mono conversion helpers
├── features.py             # 28 RF features, log-Mel spectrogram PNGs, and CNN input builders
├── build_dataset.py        # Generates paired cover/stego dataset and source-split labels.csv
├── train_rf.py             # Trains and evaluates the 800-tree Random Forest classifier
├── train_cnn.py            # Trains and evaluates the 4-block 2D CNN classifier
├── compare.py              # CLI comparison utility for RF vs. CNN predictions
├── eval_metrics.py.py      # Held-out test evaluation script
├── sender.py               # CLI tool to encrypt and embed a message into a WAV file
├── receiver.py             # CLI tool to extract and decrypt a hidden message from a WAV file
├── requirements.txt        # Python dependencies
├── models/                 # Pretrained random_forest.joblib and cnn.keras
├── templates/index.html    # Web UI template
├── static/                 # Frontend styles and client-side JavaScript
├── data/                   # Source cover WAVs and generated 1,000-clip dataset
├── recordings/             # Raw 8 kHz speech recordings
├── Presentation/           # Project presentation slides
└── docs/images/            # Report figures and evaluation plots
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- 16-bit PCM WAV audio files

### Installation

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### Run the Web Application

```bash
python app.py
```

Open `http://127.0.0.1:5000` in a browser to hide messages, extract and verify payloads, and run Random Forest / CNN steganalysis with Mel-spectrogram visualization.

### CLI Usage

Hide a secret message:

```bash
python sender.py --cover recordings/0_george_0.wav --out stego.wav --message "Confidential note" --password "strong-passphrase" --method lsb
```

Extract and decrypt a hidden message:

```bash
python receiver.py --stego stego.wav --password "strong-passphrase" --method lsb
```

### Rebuild Dataset and Retrain Models

```bash
python build_dataset.py
python train_rf.py
python train_cnn.py
```

---

## References

1. National Institute of Standards and Technology (NIST), *Advanced Encryption Standard (AES)*, FIPS PUB 197, updated 2023.
2. M. Dworkin, *Recommendation for Block Cipher Modes of Operation: Galois/Counter Mode (GCM) and GMAC*, NIST SP 800-38D, 2007.
3. L. Breiman, "Random Forests," *Machine Learning*, vol. 45, pp. 5-32, 2001.
4. I. Goodfellow, Y. Bengio, and A. Courville, *Deep Learning*, MIT Press, 2016.
5. A. A. AlSabhany, A. H. Ali, F. Ridzuan, A. H. Azni, and M. R. Mokhtar, "Digital audio steganography: Systematic review, classification, and analysis of the current state of the art," *Computer Science Review*, vol. 38, art. 100316, 2020.
