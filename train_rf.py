
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

# Random Forest classification algorithm.
from sklearn.ensemble import RandomForestClassifier

# Metrics used to evaluate classification performance.
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Extracts numerical features from WAV audio for Random Forest.
from features import extract_rf_features


# ============================================================
# PATHS
# ============================================================

# Get the absolute path of the folder containing this script.
BASE_DIR = Path(__file__).resolve().parent

# CSV contains audio filenames, class labels, and data splits.
LABELS_FILE = (
    BASE_DIR / "data" / "dataset" / "labels.csv"
)

# Folder containing the audio clips.
CLIPS_DIR = (
    BASE_DIR / "data" / "dataset" / "clips"
)

# Folder where the trained model will be stored.
MODEL_DIR = BASE_DIR / "models"

# Saved Random Forest model file.
MODEL_FILE = MODEL_DIR / "random_forest.joblib"


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 60)
print("LOADING DATASET")
print("=" * 60)

# Read the CSV file into a Pandas DataFrame.
df = pd.read_csv(LABELS_FILE)

# Display all available column names.
print("CSV columns:", list(df.columns))

# These columns are necessary for processing the dataset.
required_columns = ["filename", "split", "label"]

# Stop execution if any required column is missing.
for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Missing column in labels.csv: {column}"
        )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

# X stores numerical input features.
# y stores the corresponding class labels.
X_train = []
y_train = []

X_test = []
y_test = []

# Stores the names of extracted features.
feature_names = None

# Counts files that are missing or cannot be processed.
failed = 0

print()
print("=" * 60)
print("EXTRACTING FEATURES")
print("=" * 60)

# Iterate through every row in the CSV.
for index, row in df.iterrows():

    # Get the audio filename from the current row.
    filename = str(row["filename"])

    # Convert the label into an integer.
    # 0 = Cover Audio, 1 = Stego Audio.
    label = int(row["label"])

    # Read the split and remove unnecessary spaces.
    # lower() makes the comparison case-insensitive.
    split = str(row["split"]).lower().strip()

    # Construct the full path of the audio file.
    audio_path = CLIPS_DIR / filename

    # Skip the entry if its audio file does not exist.
    if not audio_path.exists():
        print(f"WARNING: Missing file: {filename}")
        failed += 1
        continue

    try:
        # Read the WAV file as raw bytes.
        audio_bytes = audio_path.read_bytes()

        # Extract numerical features from the audio.
        # features = numerical values used for prediction.
        # names = corresponding feature names.
        features, names = extract_rf_features(audio_bytes)

        # Store feature names from the first successful file.
        if feature_names is None:
            feature_names = names

        # Put the features and label into the correct split.
        if split == "train":

            X_train.append(features)
            y_train.append(label)

        elif split == "test":

            X_test.append(features)
            y_test.append(label)

        else:
            # Warn if the CSV contains an unexpected split.
            print(
                f"WARNING: Unknown split '{split}' "
                f"for {filename}"
            )

    except Exception as exc:
        # Count processing errors and continue with other files.
        failed += 1
        print(f"FAILED: {filename}")
        print(f"       {exc}")


# ============================================================
# CONVERT TO NUMPY ARRAYS
# ============================================================

# Convert Python lists into NumPy arrays.
# Each row represents one audio clip.
# Each column represents one extracted feature.
X_train = np.asarray(X_train, dtype=np.float64)

# Labels are integers representing the two classes.
y_train = np.asarray(y_train, dtype=np.int64)

X_test = np.asarray(X_test, dtype=np.float64)
y_test = np.asarray(y_test, dtype=np.int64)


# ============================================================
# DATASET SUMMARY
# ============================================================

print()
print("=" * 60)
print("DATASET SUMMARY")
print("=" * 60)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))

# Number of numerical features extracted per audio clip.
print("Feature count   :", X_train.shape[1])

print("Failed files    :", failed)

# Count examples of each class.
# Index 0 = Cover Audio; index 1 = Stego Audio.
print("Training labels:", np.bincount(y_train))
print("Testing labels :", np.bincount(y_test))

# Stop if no usable training examples exist.
if len(X_train) == 0:
    raise RuntimeError("Training dataset is empty.")

# Stop if no usable testing examples exist.
if len(X_test) == 0:
    raise RuntimeError("Testing dataset is empty.")


# ============================================================
# RANDOM FOREST CLASSIFIER
# ============================================================

print()
print("=" * 60)
print("TRAINING RANDOM FOREST")
print("=" * 60)

rf = RandomForestClassifier(

    # Build 800 decision trees.
    # More trees can improve stability but require more time.
    n_estimators=800,

    # None allows trees to grow until other stopping
    # conditions are met.
    max_depth=None,

    # Minimum samples required to split an internal node.
    min_samples_split=2,

    # Minimum samples required at a leaf node.
    min_samples_leaf=1,

    # Consider all features when looking for the best split.
    max_features=None,

    # Use bootstrap samples when constructing individual trees.
    bootstrap=True,

    # Adjust class weights using each tree's bootstrap sample.
    # Helps handle class imbalance.
    class_weight="balanced_subsample",

    # Makes the random operations reproducible.
    random_state=42,

    # Use all available CPU cores for parallel computation.
    n_jobs=-1
)

# Train the Random Forest using features and actual labels.
# The forest learns patterns that distinguish cover and stego.
rf.fit(X_train, y_train)


# ============================================================
# PREDICTION
# ============================================================

# Predict labels for the training data.
# This measures how well the model fits its training examples.
train_predictions = rf.predict(X_train)

# Predict labels for previously held-out test data.
test_predictions = rf.predict(X_test)


# ============================================================
# ACCURACY CALCULATION
# ============================================================

# Fraction of training predictions that are correct.
train_accuracy = accuracy_score(
    y_train, train_predictions
)

# Fraction of test predictions that are correct.
test_accuracy = accuracy_score(
    y_test, test_predictions
)


# ============================================================
# RESULTS
# ============================================================

print()
print("=" * 60)
print("RESULTS")
print("=" * 60)

print(f"Training Accuracy : {train_accuracy * 100:.2f}%")
print(f"Testing Accuracy  : {test_accuracy * 100:.2f}%")

# Displays precision, recall, F1-score, and sample counts
# separately for Cover Audio and Stego Audio.
print()
print("Classification Report:")
print()

print(
    classification_report(
        y_test,
        test_predictions,
        target_names=["Cover Audio", "Stego Audio"],
        digits=4
    )
)

# Confusion matrix compares actual and predicted classes.
# Rows represent actual labels; columns represent predictions.
print("Confusion Matrix:")

print(
    confusion_matrix(
        y_test,
        test_predictions
    )
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

print()
print("=" * 60)
print("FEATURE IMPORTANCE")
print("=" * 60)

# Estimate each feature's contribution to reducing
# impurity across the fitted decision trees.
importance = rf.feature_importances_

# Pair each feature name with its importance score.
# Sort from highest importance to lowest importance.
ranking = sorted(
    zip(feature_names, importance),
    key=lambda x: x[1],
    reverse=True
)

# Display the ranked features.
for name, value in ranking:
    print(f"{name:<35} {value:.6f}")


# ============================================================
# SAVE MODEL
# ============================================================

# Create the models folder if it does not exist.
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Save the fitted model so it can be loaded later
# without training all 800 trees again.
joblib.dump(rf, MODEL_FILE)

print()
print("=" * 60)
print("MODEL SAVED")
print("=" * 60)

print(MODEL_FILE)

print()
print("Random Forest training completed.")
