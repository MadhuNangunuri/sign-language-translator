"""
classifier.py
-------------
ML-based sign classifier.
Loads a trained scikit-learn model if one exists, otherwise falls back to
the rule-based recognizer in sign_detector.py.
"""

import os
import pickle
import numpy as np
from typing import Optional, Tuple

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "sign_model.pkl")
LABELS_PATH = os.path.join(os.path.dirname(__file__), "models", "sign_labels.pkl")


class SignClassifier:
    def __init__(self):
        self.model = None
        self.labels: list = []
        self._load()

    # ------------------------------------------------------------------

    def is_loaded(self) -> bool:
        return self.model is not None

    def predict(self, features: np.ndarray) -> Tuple[Optional[str], float]:
        """
        Return (label, confidence) or (None, 0.0) if no model loaded.
        """
        if self.model is None or features is None:
            return None, 0.0
        try:
            proba = self.model.predict_proba([features])[0]
            idx = int(np.argmax(proba))
            confidence = float(proba[idx])
            label = self.labels[idx] if idx < len(self.labels) else "Unknown"
            return label, confidence
        except Exception:
            return None, 0.0

    # ------------------------------------------------------------------

    def _load(self):
        if os.path.exists(MODEL_PATH) and os.path.exists(LABELS_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.model = pickle.load(f)
                with open(LABELS_PATH, "rb") as f:
                    self.labels = pickle.load(f)
                print(f"[Classifier] Loaded model — {len(self.labels)} classes")
            except Exception as e:
                print(f"[Classifier] Could not load model: {e}")
