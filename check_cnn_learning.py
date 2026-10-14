
import csv
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

from features import make_cnn_input
from train_cnn import build_model

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def main():
    print("=" * 60)
    print("CNN LEARNING DIAGNOSTIC - STEP 7")
    print("=" * 60)

    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    train_rows = [r for r in rows if r["split"] == "train"]

    X, y = [], []

    for index, row in enumerate(train_rows, start=1):
        path = CLIPS_DIR / row["filename"]

        if not path.exists():
            continue

        try:
            features = make_cnn_input(path.read_bytes())[0]
            X.append(features)
            y.append(int(row["label"]))
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}")

        if index % 100 == 0:
            print(f"Processed {index}/{len(train_rows)} training records")

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=np.int32)

    print("\nLoaded X shape:", X.shape)
    print("Loaded y shape:", y.shape)
    print("Label counts:", dict(zip(*np.unique(y, return_counts=True))))

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    tf.keras.utils.set_random_seed(42)
    model = build_model()

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=8,
        batch_size=16,
        shuffle=True,
        verbose=2
    )

    print("\nEPOCH SUMMARY")
    print("-" * 60)
    print(f"{'Epoch':<8}{'Train acc':<15}{'Val acc':<15}{'Train loss':<15}{'Val loss':<15}")

    for i in range(len(history.history["accuracy"])):
        print(
            f"{i + 1:<8}"
            f"{history.history['accuracy'][i]:<15.4f}"
            f"{history.history['val_accuracy'][i]:<15.4f}"
            f"{history.history['loss'][i]:<15.4f}"
            f"{history.history['val_loss'][i]:<15.4f}"
        )

    print("\nThis diagnostic uses only the training split.")
    print("The held-out test split has not been used.")
    print("\nSTEP 7 COMPLETE")


if __name__ == "__main__":
    main()
