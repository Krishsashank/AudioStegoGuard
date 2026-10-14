
import csv
from pathlib import Path
import numpy as np

from features import make_cnn_input
from train_cnn import build_model

BASE_DIR = Path(__file__).resolve().parent
CLIPS_DIR = BASE_DIR / "data" / "dataset" / "clips"
LABELS_FILE = BASE_DIR / "data" / "dataset" / "labels.csv"


def main():
    print("=" * 60)
    print("CNN INPUT SHAPE CHECK - STEP 4")
    print("=" * 60)

    with open(LABELS_FILE, "r", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    print("Total dataset records:", len(rows))

    sample_rows = rows[:5]
    feature_shapes = []

    for row in sample_rows:
        path = CLIPS_DIR / row["filename"]

        if not path.exists():
            print("MISSING:", path.name)
            continue

        features = make_cnn_input(path.read_bytes())

        print("\nFile:", path.name)
        print("Label:", row["label"])
        print("Feature shape:", features.shape)
        feature_shapes.append(features.shape)

    print("\n" + "-" * 60)

    model = build_model()

    print("Model expected input:", model.input_shape)
    print("Model output shape:", model.output_shape)

    if feature_shapes:
        actual_shape = feature_shapes[0][1:]
        expected_shape = model.input_shape[1:]

        print("Feature shape without batch dimension:", actual_shape)
        print("Expected shape without batch dimension:", expected_shape)
        print("Shapes match:", actual_shape == expected_shape)

    print("\nSTEP 4 COMPLETE")


if __name__ == "__main__":
    main()
