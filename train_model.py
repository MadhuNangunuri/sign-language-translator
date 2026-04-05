"""
train_model.py
--------------
Train a RandomForest classifier on the collected sign data.

Usage
-----
    python train_model.py

Reads  data/sign_data.csv
Saves  models/sign_model.pkl  and  models/sign_labels.pkl
"""

import os
import csv
import pickle
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

DATA_FILE   = os.path.join(os.path.dirname(__file__), "data", "sign_data.csv")
MODEL_DIR   = os.path.join(os.path.dirname(__file__), "models")
MODEL_FILE  = os.path.join(MODEL_DIR, "sign_model.pkl")
LABELS_FILE = os.path.join(MODEL_DIR, "sign_labels.pkl")


def load_data():
    X, y = [], []
    with open(DATA_FILE, "r") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            y.append(row[0])
            X.append([float(v) for v in row[1:]])
    return np.array(X, dtype=np.float32), np.array(y)


def train():
    if not os.path.exists(DATA_FILE):
        print(f"ERROR: No data file found at {DATA_FILE}")
        print("Run  collect_data.py  first to gather training samples.")
        return

    print("Loading data …")
    X, y = load_data()
    print(f"  {len(X)} samples, {len(set(y))} classes: {sorted(set(y))}")

    if len(set(y)) < 2:
        print("ERROR: Need at least 2 classes to train.")
        return

    # Encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc
    )

    print("Training RandomForest …")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # Evaluation
    y_pred = clf.predict(X_test)
    print("\nTest-set report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))

    cv_scores = cross_val_score(clf, X, y_enc, cv=5, scoring="accuracy")
    print(f"5-fold CV accuracy: {cv_scores.mean()*100:.1f}% ± {cv_scores.std()*100:.1f}%")

    # Save
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(clf, f)
    with open(LABELS_FILE, "wb") as f:
        pickle.dump(list(le.classes_), f)

    print(f"\nModel saved to  {MODEL_FILE}")
    print("Restart main.py to use the trained model.")


if __name__ == "__main__":
    train()
