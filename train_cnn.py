
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf

# These metrics are used to evaluate the CNN's performance.
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Converts the audio data into a spectrogram suitable for the CNN.
from features import make_lsb_cnn_input


# ============================================================
# PATHS AND HYPERPARAMETERS
# ============================================================

# __file__ represents the path of the current Python script.
# resolve() converts it into an absolute path.
BASE_DIR = Path(__file__).resolve().parent

# Folder containing the audio clips.
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"

# CSV file containing filenames, labels, and train/test splits.
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"

# Folder and path used to save the trained CNN model.
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "cnn.keras"

# Seed makes random operations more reproducible.
SEED = 42

# Number of samples processed in one training batch.
BATCH_SIZE = 16

# Maximum number of complete passes through the training data.
EPOCHS = 30

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ============================================================
# READ DATASET
# ============================================================

def read_dataset():
    # Open labels.csv in read mode using UTF-8 encoding.
    with open(LABELS_FILE, "r", encoding="utf-8") as file:

        # DictReader converts each CSV row into a dictionary.
        # Example: row["filename"], row["label"], row["split"]
        return list(csv.DictReader(file))


# ============================================================
# LOAD AUDIO SPECTROGRAMS
# ============================================================

def load_examples(rows):
    X = []  # Stores spectrograms (input features).
    y = []  # Stores corresponding class labels.

    for index, row in enumerate(rows, start=1):

        # Construct the complete path of the current audio clip.
        path = CLIPS_DIR / row["filename"]

        # Skip files that are missing instead of crashing.
        if not path.exists():
            print(f"WARNING: Missing file: {path.name}")
            continue

        try:
            # Read the WAV file as raw bytes.
            with open(path, "rb") as file:
                audio_bytes = file.read()

            # Convert audio into a CNN-ready spectrogram.
            # [0] selects the first returned spectrogram.
            spectrogram = make_lsb_cnn_input(audio_bytes)[0]

            # X contains the input features.
            X.append(spectrogram)

            # 0 = Cover Audio; 1 = Stego Audio.
            y.append(int(row["label"]))

        except Exception as exc:
            # Skip a file if it cannot be processed.
            print(f"WARNING: Could not process {path.name}: {exc}")
            continue

        # Print progress after every 50 listed files.
        if index % 50 == 0:
            print(f"Processed {index} files...")

    # Convert Python lists into NumPy arrays.
    # float32 is suitable for neural network input.
    # int32 stores the binary class labels.
    return (
        np.asarray(X, dtype=np.float32),
        np.asarray(y, dtype=np.int32)
    )


# ============================================================
# BUILD CNN MODEL
# ============================================================

def build_model():

    # Sequential means layers are arranged one after another.
    model = tf.keras.Sequential([

        # Each input spectrogram has height 128, width 128,
        # and one channel (grayscale).
        tf.keras.layers.Input(shape=(128, 128, 1)),

        # Conv2D learns local patterns from the spectrogram.
        # 16 filters learn different types of features.
        # A 3x3 kernel examines small neighboring regions.
        # ReLU introduces non-linearity.
        # same padding preserves the spatial dimensions.
        tf.keras.layers.Conv2D(
            16, (3, 3),
            activation="relu",
            padding="same"
        ),

        # Reduces height and width by approximately half.
        # This reduces computation and retains useful features.
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Learn more complex patterns using 32 filters.
        tf.keras.layers.Conv2D(
            32, (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # Extract increasingly complex spectrogram features.
        tf.keras.layers.Conv2D(
            64, (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D((2, 2)),

        # 128 filters learn deeper, higher-level patterns.
        tf.keras.layers.Conv2D(
            128, (3, 3),
            activation="relu",
            padding="same"
        ),

        # Converts the feature maps into a single value
        # per feature channel by averaging spatial positions.
        # Uses fewer parameters than flattening all positions.
        tf.keras.layers.GlobalAveragePooling2D(),

        # Fully connected layer combines learned features.
        tf.keras.layers.Dense(64, activation="relu"),

        # Randomly disables 30% of units during training.
        # Helps reduce overfitting.
        tf.keras.layers.Dropout(0.3),

        # Produces one probability between 0 and 1.
        # Near 0 = Cover Audio; near 1 = Stego Audio.
        tf.keras.layers.Dense(1, activation="sigmoid")
    ])

    # Configure how the model learns.
    model.compile(
        # Adam adjusts model parameters using gradients.
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.0001
        ),

        # Suitable for binary classification (labels 0 and 1).
        loss="binary_crossentropy",

        # Reports the proportion of correct predictions.
        metrics=["accuracy"]
    )

    return model


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    print("=" * 60)
    print("TRAINING CNN")
    print("=" * 60)

    # Ensure dataset preparation has already been completed.
    if not LABELS_FILE.exists():
        raise RuntimeError(
            "labels.csv does not exist. Run build_dataset.py first."
        )

    rows = read_dataset()

    # Use the predefined training and testing splits.
    train_rows = [
        row for row in rows if row["split"] == "train"
    ]

    test_rows = [
        row for row in rows if row["split"] == "test"
    ]

    # Stop if either split has no entries.
    if not train_rows or not test_rows:
        raise RuntimeError("Training or testing split is empty.")

    print(f"Training samples listed: {len(train_rows)}")
    print(f"Testing samples listed : {len(test_rows)}")

    # Convert training and testing audio into spectrograms.
    print("\nLoading training spectrograms...")
    X_train, y_train = load_examples(train_rows)

    print("\nLoading testing spectrograms...")
    X_test, y_test = load_examples(test_rows)

    # Check that usable audio was loaded.
    if len(X_train) == 0 or len(X_test) == 0:
        raise RuntimeError("No usable training or testing samples loaded.")

    # Binary classification needs both classes in training data.
    if len(np.unique(y_train)) < 2:
        raise RuntimeError("Training data must contain both classes.")

    # Both classes are also needed for meaningful test evaluation.
    if len(np.unique(y_test)) < 2:
        raise RuntimeError("Testing data must contain both classes.")

    print("\nTraining input shape:", X_train.shape)
    print("Testing input shape :", X_test.shape)

    # Display the number of samples for each class.
    # Index 0 = Cover; index 1 = Stego.
    print("\nTraining class counts:", np.bincount(y_train, minlength=2))
    print("Testing class counts :", np.bincount(y_test, minlength=2))

    # ========================================================
    # CLASS WEIGHTS
    # ========================================================

    # Calculate how many examples belong to each class.
    class_counts = np.bincount(y_train, minlength=2)

    # Assign larger weights to less frequent classes.
    # This helps prevent the model from ignoring a minority class.
    # Weights are calculated using training data only.
    class_weights = {
        i: len(y_train) / (2.0 * class_counts[i])
        for i in range(2)
        if class_counts[i] > 0
    }

    print("Class weights:", class_weights)

    # ========================================================
    # CREATE THE MODEL
    # ========================================================

    model = build_model()

    # Display layers, output shapes, and parameter counts.
    model.summary()

    # ========================================================
    # TRAINING CALLBACKS
    # ========================================================

    callbacks = [

        # Stop training if validation loss does not improve
        # for 6 consecutive epochs.
        # Restore the weights from the best validation epoch.
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1
        ),

        # Reduce the learning rate when validation loss
        # stops improving for 2 consecutive epochs.
        # Helps the model make smaller adjustments.
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1
        )
    ]

    # ========================================================
    # TRAIN THE CNN
    # ========================================================

    print("\nTraining CNN...")

    history = model.fit(
        X_train,              # Training spectrograms.
        y_train,              # Training labels.
        validation_split=0.2, # Reserve 20% of training data
                              # for validation.
        epochs=EPOCHS,        # Maximum 30 epochs.
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        class_weight=class_weights,
        shuffle=True,         # Shuffle training samples.
        verbose=1
    )

    # Find the epoch with the lowest validation loss.
    best_epoch = int(np.argmin(history.history["val_loss"])) + 1

    print(f"\nBest validation-loss epoch: {best_epoch}")
    print(f"Best validation loss: {min(history.history['val_loss']):.4f}")

    # Report validation accuracy at that same epoch.
    print(
        "Validation accuracy at best-loss epoch: "
        f"{history.history['val_accuracy'][best_epoch - 1] * 100:.2f}%"
    )

    # ========================================================
    # EVALUATE THE CNN
    # ========================================================

    print("\n" + "=" * 60)
    print("CNN TEST RESULTS")
    print("=" * 60)

    # The model outputs probabilities, not class labels.
    y_probability = model.predict(X_test, verbose=0).ravel()

    # Threshold of 0.5 converts probabilities into classes.
    # Probability >= 0.5 means Stego Audio (class 1).
    # Probability < 0.5 means Cover Audio (class 0).
    y_pred = (y_probability >= 0.5).astype(np.int32)

    # Accuracy: fraction of all predictions that are correct.
    accuracy = accuracy_score(y_test, y_pred)

    # Precision: of predicted stego clips, how many are stego?
    precision = precision_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    # Recall: of actual stego clips, how many were detected?
    recall = recall_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    # F1-score balances precision and recall.
    f1 = f1_score(
        y_test, y_pred, pos_label=1, zero_division=0
    )

    print(f"\nAccuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall   : {recall * 100:.2f}%")
    print(f"F1-score : {f1 * 100:.2f}%")

    # Show precision, recall, and F1-score for both classes.
    print("\nClassification Report:\n")

    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Cover Audio", "Stego Audio"],
            digits=4,
            zero_division=0
        )
    )

    # Rows = actual classes; columns = predicted classes.
    # Matrix order is Cover (0), Stego (1).
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred, labels=[0, 1]))

    # Count how many samples were predicted as each class.
    print("\nPrediction distribution:")
    print("Predicted Cover:", int(np.sum(y_pred == 0)))
    print("Predicted Stego:", int(np.sum(y_pred == 1)))

    # Display the range and average of predicted probabilities.
    print("\nProbability summary:")
    print(f"Minimum: {y_probability.min():.4f}")
    print(f"Maximum: {y_probability.max():.4f}")
    print(f"Mean   : {y_probability.mean():.4f}")

    # ========================================================
    # SAVE TRAINED MODEL
    # ========================================================

    # Create the models directory if it does not exist.
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # Save the trained CNN in Keras format.
    # This lets us load it later without retraining.
    model.save(MODEL_PATH)

    print("\nCNN saved to:")
    print(MODEL_PATH)

    print("\nCNN training and evaluation completed.")


# Execute main() only when this file is run directly.
# It will not automatically execute when imported as a module.
if __name__ == "__main__":
    main()
