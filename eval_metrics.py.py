"""
Compute Accuracy, Precision, Recall and F1 for BOTH models
on the held-out test split. Put this file next to features.py
and run:  python eval_metrics.py
"""
import csv
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix,
)

from features import extract_rf_features, make_cnn_input

BASE = Path(__file__).resolve().parent
CLIPS = BASE / "data" / "dataset" / "clips"
LABELS = BASE / "data" / "dataset" / "labels.csv"

rf = joblib.load(BASE / "models" / "random_forest.joblib")
cnn = tf.keras.models.load_model(BASE / "models" / "cnn.keras")

y_true, rf_X, cnn_X = [], [], []

with open(LABELS, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["split"].strip().lower() != "test":
            continue
        path = CLIPS / row["filename"]
        if not path.exists():
            continue
        audio = path.read_bytes()
        rf_X.append(extract_rf_features(audio)[0])
        cnn_X.append(make_cnn_input(audio)[0])
        y_true.append(int(row["label"]))

y_true = np.asarray(y_true)
rf_pred = rf.predict(np.asarray(rf_X, dtype=np.float64))
cnn_pred = (
    cnn.predict(np.asarray(cnn_X, dtype=np.float32), verbose=0)
    .reshape(-1) >= 0.5
).astype(int)


def report(name, pred):
    print(f"\n{name}")
    print(f"  Accuracy : {accuracy_score(y_true, pred) * 100:.2f}%")
    print(f"  Precision: {precision_score(y_true, pred, zero_division=0) * 100:.2f}%")
    print(f"  Recall   : {recall_score(y_true, pred, zero_division=0) * 100:.2f}%")
    print(f"  F1-score : {f1_score(y_true, pred, zero_division=0) * 100:.2f}%")
    print("  Confusion matrix [[TN FP] [FN TP]]:")
    print(confusion_matrix(y_true, pred))


print(f"Test clips: {len(y_true)}  (stego = {int(y_true.sum())})")
report("Random Forest", rf_pred)
report("CNN", cnn_pred)
print(f"\nRF / CNN agreement: {np.mean(rf_pred == cnn_pred) * 100:.2f}%")