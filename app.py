import base64
from pathlib import Path

import joblib
import numpy as np

from flask import (
    Flask,
    jsonify,
    render_template,
    request
)

from werkzeug.exceptions import RequestEntityTooLarge

from crypto_utils import (
    encrypt_message,
    decrypt_message
)

from features import (
    extract_rf_features,
    make_lsb_cnn_input,
    make_spectrogram_png
)
from stego import (
    capacity,
    embed_payload,
    extract_payload,
    validate_wav
)


# ============================================================
# FLASK APPLICATION
# ============================================================

app = Flask(
    __name__,
    template_folder="templates",
    static_folder="static"
)


# ============================================================
# CONFIGURATION
# ============================================================

MAX_FILE_SIZE = 20 * 1024 * 1024

app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE



BASE_DIR = Path(
    __file__
).resolve().parent


RF_MODEL_PATH = (
    BASE_DIR
    / "models"
    / "random_forest.joblib"
)


CNN_MODEL_PATH = (
    BASE_DIR
    / "models"
    / "cnn.keras"
)


# Loaded only when needed
rf_model = None
cnn_model = None


# ============================================================
# ERROR HANDLER — FILE TOO LARGE
# ============================================================

@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(error):

    print()
    print("=" * 60)
    print("FILE TOO LARGE")
    print("=" * 60)
    print(error)

    return jsonify(
        success=False,
        error=(
            "File is too large. "
            "Maximum allowed size is 20 MB."
        )
    ), 413


# ============================================================
# SECURITY HEADERS
# ============================================================

@app.after_request
def add_security_headers(response):

    response.headers[
        "X-Content-Type-Options"
    ] = "nosniff"

    response.headers[
        "X-Frame-Options"
    ] = "DENY"

    response.headers[
        "Referrer-Policy"
    ] = "no-referrer"

    return response


# ============================================================
# HOME PAGE
# ============================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# ============================================================
# GET UPLOADED WAV
# ============================================================

def get_uploaded_wav(
    field="audio"
):
    """
    Read and validate the uploaded WAV file.

    The audio is kept in memory and is not
    permanently stored on the server.
    """

    uploaded = request.files.get(
        field
    )

    if uploaded is None:

        raise ValueError(
            "Please select a WAV audio file."
        )

    filename = (
        uploaded.filename
        or ""
    )

    if not filename:

        raise ValueError(
            "Please select an audio file."
        )

    if not filename.lower().endswith(
        ".wav"
    ):

        raise ValueError(
            "Only WAV files are supported."
        )

    data = uploaded.read()

    if not data:

        raise ValueError(
            "The uploaded audio file is empty."
        )

    if len(data) > MAX_FILE_SIZE:

        raise ValueError(
            "File is too large. "
            "Maximum allowed size is 20 MB."
        )

    # Validate WAV format
    validate_wav(
        data
    )

    return data, filename


# ============================================================
# HIDE MESSAGE
# ============================================================

@app.route(
    "/api/hide",
    methods=["POST"]
)
def hide():

    print()
    print("=" * 60)
    print("HIDE MESSAGE REQUEST")
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # AUDIO
        # ----------------------------------------------------

        wav, filename = (
            get_uploaded_wav()
        )

        print(
            "Audio file:",
            filename
        )

        print(
            "Audio size:",
            len(wav),
            "bytes"
        )

        # ----------------------------------------------------
        # FORM DATA
        # ----------------------------------------------------

        message = request.form.get(
            "message",
            ""
        )

        password = request.form.get(
            "password",
            ""
        )

        method = request.form.get(
            "method",
            "lsb"
        )

        message = message.strip()

        password = password.strip()

        method = method.lower().strip()

        print(
            "Method:",
            method
        )

        print(
            "Message length:",
            len(message)
        )

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not message:

            raise ValueError(
                "Please enter a message."
            )

        if not password:

            raise ValueError(
                "Please enter an encryption password."
            )

        if method not in (
            "lsb",
            "phase"
        ):

            raise ValueError(
                "Invalid steganography method. "
                "Choose LSB or Phase."
            )

        # ----------------------------------------------------
        # CAPACITY
        # ----------------------------------------------------

        print(
            "Checking audio capacity..."
        )

        info = capacity(
            wav,
            method
        )

        max_plaintext = int(
            info.get(
                "max_plaintext_bytes",
                0
            )
        )

        message_bytes = len(
            message.encode(
                "utf-8"
            )
        )

        print(
            "Maximum plaintext:",
            max_plaintext,
            "bytes"
        )

        print(
            "Message:",
            message_bytes,
            "bytes"
        )

        if message_bytes > max_plaintext:

            raise ValueError(
                "Message is too large for "
                "this audio file. "
                f"Maximum message size is "
                f"{max_plaintext} bytes."
            )

        # ----------------------------------------------------
        # ENCRYPT
        # ----------------------------------------------------

        print(
            "Encrypting message..."
        )

        encrypted = encrypt_message(
            message,
            password
        )

        print(
            "Encrypted package:",
            len(encrypted),
            "bytes"
        )

        # ----------------------------------------------------
        # EMBED
        # ----------------------------------------------------

        print(
            "Embedding encrypted message..."
        )

        stego = embed_payload(
            wav,
            encrypted,
            method
        )

        if not stego:

            raise ValueError(
                "Steganography returned an empty WAV file."
            )

        print(
            "Stego WAV created:",
            len(stego),
            "bytes"
        )

        # ----------------------------------------------------
        # OUTPUT NAME
        # ----------------------------------------------------

        output_name = (
            f"{Path(filename).stem}"
            f"_stego.wav"
        )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        response = jsonify(

            success=True,

            message=(
                "Message hidden successfully."
            ),

            method=method,

            capacity_bytes=(
                max_plaintext
            ),

            message_bytes=(
                message_bytes
            ),

            encrypted_bytes=(
                len(encrypted)
            ),

            audio_base64=(
                base64.b64encode(
                    stego
                ).decode(
                    "ascii"
                )
            ),

            filename=(
                output_name
            ),

            mime="audio/wav"
        )

        print(
            "Hide operation completed successfully."
        )

        return response

    # --------------------------------------------------------
    # EXPECTED USER ERRORS
    # --------------------------------------------------------

    except ValueError as exc:

        print()
        print(
            "HIDE VALUE ERROR:"
        )

        print(
            str(exc)
        )

        print("=" * 60)

        return jsonify(
            success=False,
            error=str(exc)
        ), 400

    # --------------------------------------------------------
    # UNEXPECTED ERROR
    # --------------------------------------------------------

    except Exception as exc:

        import traceback

        print()
        print("=" * 60)
        print(
            "HIDE MESSAGE ERROR"
        )
        print("=" * 60)

        print(
            "Error type:",
            type(exc).__name__
        )

        print(
            "Error:",
            str(exc)
        )

        print()
        print(
            "FULL TRACEBACK:"
        )

        traceback.print_exc()

        print("=" * 60)

        return jsonify(
            success=False,
            error=(
                "Failed to create the stego WAV file. "
                f"{type(exc).__name__}: {str(exc)}"
            )
        ), 500


# ============================================================
# EXTRACT MESSAGE
# ============================================================

@app.route(
    "/api/extract",
    methods=["POST"]
)
def extract():

    print()
    print("=" * 60)
    print("EXTRACT MESSAGE REQUEST")
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # AUDIO
        # ----------------------------------------------------

        wav, filename = (
            get_uploaded_wav()
        )

        print(
            "Audio file:",
            filename
        )

        # ----------------------------------------------------
        # PASSWORD
        # ----------------------------------------------------

        password = request.form.get(
            "password",
            ""
        )

        method = request.form.get(
            "method",
            "lsb"
        )

        password = password.strip()

        method = method.lower().strip()

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not password:

            raise ValueError(
                "Please enter the password."
            )

        if method not in (
            "lsb",
            "phase"
        ):

            raise ValueError(
                "Invalid steganography method."
            )

        # ----------------------------------------------------
        # EXTRACT
        # ----------------------------------------------------

        print(
            "Extracting hidden payload..."
        )

        encrypted_package = (
            extract_payload(
                wav,
                method
            )
        )

        print(
            "Encrypted package extracted:",
            len(encrypted_package),
            "bytes"
        )

        # ----------------------------------------------------
        # DECRYPT
        # ----------------------------------------------------

        print(
            "Decrypting message..."
        )

        message = decrypt_message(
            encrypted_package,
            password
        )

        print(
            "Message successfully recovered."
        )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify(

            success=True,

            message=(
                "Message extracted successfully."
            ),

            extracted_message=(
                message
            ),

            filename=(
                filename
            ),

            method=(
                method
            )
        )

    except ValueError as exc:

        print()
        print(
            "EXTRACT VALUE ERROR:"
        )

        print(
            str(exc)
        )

        print("=" * 60)

        return jsonify(
            success=False,
            error=str(exc)
        ), 400

    except Exception as exc:

        import traceback

        print()
        print("=" * 60)
        print(
            "EXTRACT MESSAGE ERROR"
        )
        print("=" * 60)

        print(
            "Error type:",
            type(exc).__name__
        )

        print(
            "Error:",
            str(exc)
        )

        traceback.print_exc()

        print("=" * 60)

        return jsonify(
            success=False,
            error=(
                "Failed to extract message. "
                f"{type(exc).__name__}: {str(exc)}"
            )
        ), 500


# ============================================================
# RANDOM FOREST MODEL
# ============================================================

def get_rf():

    global rf_model

    if rf_model is None:

        if not RF_MODEL_PATH.exists():

            raise FileNotFoundError(
                "Random Forest model is missing. "
                "Run train_rf.py first."
            )

        print(
            "Loading Random Forest model..."
        )

        rf_model = joblib.load(
            RF_MODEL_PATH
        )

        print(
            "Random Forest loaded."
        )

    return rf_model


# ============================================================
# CNN MODEL
# ============================================================

def get_cnn():

    global cnn_model

    if cnn_model is None:

        if not CNN_MODEL_PATH.exists():

            raise FileNotFoundError(
                "CNN model is missing. "
                "Run train_cnn.py first."
            )

        print(
            "Loading CNN model..."
        )

        from tensorflow import keras

        cnn_model = (
            keras.models.load_model(
                CNN_MODEL_PATH
            )
        )

        print(
            "CNN loaded."
        )

    return cnn_model


# ============================================================
# RANDOM FOREST PROBABILITY
# ============================================================

def rf_probability(
    model,
    feature_vector
):

    # New features.py returns:
    #
    # (
    #     feature_vector,
    #     feature_names
    # )
    #
    # Make sure we pass a 2-D array
    # into scikit-learn.

    x = np.asarray(
        feature_vector,
        dtype=np.float64
    )

    if x.ndim == 1:

        x = x.reshape(
            1,
            -1
        )

    if hasattr(
        model,
        "predict_proba"
    ):

        probabilities = np.asarray(
            model.predict_proba(x)
        )

        classes = list(
            getattr(
                model,
                "classes_",
                [0, 1]
            )
        )

        if 1 in classes:

            index = classes.index(1)

        else:

            index = (
                probabilities.shape[1] - 1
            )

        return float(
            np.clip(
                probabilities[
                    0,
                    index
                ],
                0.0,
                1.0
            )
        )

    prediction = model.predict(
        x
    )

    return float(
        prediction[0] == 1
    )


# ============================================================
# CNN PROBABILITY
# ============================================================
def cnn_probability(model, x):
    prediction = np.asarray(
        model.predict(x, verbose=0)
    )

    if prediction.size == 1:
        return float(
            np.clip(
                prediction.reshape(-1)[0],
                0.0,
                1.0
            )
        )

    prediction = prediction.reshape(
        prediction.shape[0], -1
    )

    if prediction.shape[1] > 1:
        probability = prediction[0, 1]
    else:
        probability = prediction[0, 0]

    return float(
        np.clip(probability, 0.0, 1.0)
    )


# ============================================================
# ML STEGANALYSIS
# ============================================================

@app.route(
    "/api/detect",
    methods=["POST"]
)
def detect():

    print()
    print("=" * 60)
    print("ML DETECTION REQUEST")
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # AUDIO
        # ----------------------------------------------------

        wav, filename = (
            get_uploaded_wav()
        )

        # ----------------------------------------------------
        # LOAD MODELS
        # ----------------------------------------------------

        rf = get_rf()

        cnn = get_cnn()

        # ----------------------------------------------------
        # RANDOM FOREST FEATURES
        # ----------------------------------------------------

        print(
            "Extracting Random Forest features..."
        )

        rf_features, rf_feature_names = (
            extract_rf_features(
                wav
            )
        )

        print(
            "RF feature count:",
            len(rf_features)
        )

        # ----------------------------------------------------
        # RANDOM FOREST
        # ----------------------------------------------------

        rf_p = rf_probability(
            rf,
            rf_features
        )

        # ----------------------------------------------------
        # CNN INPUT
        # ----------------------------------------------------

        print("Creating CNN input...")

        cnn_input = make_lsb_cnn_input(wav)
        # ----------------------------------------------------
        # CNN
        # ----------------------------------------------------

        cnn_p = cnn_probability(
            cnn,
            cnn_input
        )

        # ----------------------------------------------------
        # LABELS
        # ----------------------------------------------------

        rf_label = (
            "Stego Audio"
            if rf_p >= 0.5
            else "Cover Audio"
        )

        cnn_label = (
            "Stego Audio"
            if cnn_p >= 0.5
            else "Cover Audio"
        )

        agreement = (
            rf_label == cnn_label
        )

        if agreement:

            agreement_text = (
                f"Both models predict: "
                f"{rf_label}"
            )

        else:

            agreement_text = (
                "Models disagree on the prediction."
            )

        # ----------------------------------------------------
        # SPECTROGRAM
        # ----------------------------------------------------

        spectrogram_bytes = (
            make_spectrogram_png(
                wav
            )
        )

        spectrogram_base64 = (
            base64.b64encode(
                spectrogram_bytes
            ).decode(
                "ascii"
            )
        )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        return jsonify(

            success=True,

            filename=filename,

            random_forest={

                "prediction": rf_label,

                "stego_probability": rf_p,

                "clean_probability": (
                    1.0 - rf_p
                )
            },

            cnn={

                "prediction": cnn_label,

                "stego_probability": cnn_p,

                "clean_probability": (
                    1.0 - cnn_p
                )
            },

            agreement=agreement,

            agreement_text=agreement_text,

            spectrogram=(
                spectrogram_base64
            ),

            feature_count=(
                len(rf_features)
            )
        )

    except FileNotFoundError as exc:

        print(
            "MODEL ERROR:",
            str(exc)
        )

        return jsonify(
            success=False,
            error=str(exc)
        ), 503

    except ValueError as exc:

        print(
            "DETECT VALUE ERROR:",
            str(exc)
        )

        return jsonify(
            success=False,
            error=str(exc)
        ), 400

    except Exception as exc:

        import traceback

        print()
        print("=" * 60)
        print(
            "ML DETECTION ERROR"
        )
        print("=" * 60)

        print(
            "Error type:",
            type(exc).__name__
        )

        print(
            "Error:",
            str(exc)
        )

        traceback.print_exc()

        print("=" * 60)

        return jsonify(
            success=False,
            error=(
                "ML analysis failed. "
                f"{type(exc).__name__}: {str(exc)}"
            )
        ), 500


# ============================================================
# HEALTH CHECK
# ============================================================

@app.route(
    "/api/health",
    methods=["GET"]
)
def health():

    return jsonify(

        success=True,

        backend=True,

        random_forest_model=(
            RF_MODEL_PATH.exists()
        ),

        cnn_model=(
            CNN_MODEL_PATH.exists()
        )
    )


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":

    print()
    print("=" * 60)
    print("SECURE AUDIO COMMUNICATION")
    print("=" * 60)

    print(
        "Project directory:",
        BASE_DIR
    )

    print(
        "Random Forest model:",
        RF_MODEL_PATH
    )

    print(
        "Random Forest exists:",
        RF_MODEL_PATH.exists()
    )

    print(
        "CNN model:",
        CNN_MODEL_PATH
    )

    print(
        "CNN exists:",
        CNN_MODEL_PATH.exists()
    )

    print()
    print(
        "Server:",
        "http://127.0.0.1:5000"
    )

    print("=" * 60)
    print()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )