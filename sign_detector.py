"""
sign_detector.py
----------------
Handles real-time hand landmark detection using MediaPipe.
Extracts features and performs rule-based ASL gesture recognition.
"""

import cv2
import mediapipe as mp
import numpy as np
from typing import Optional, Tuple, List


class SignDetector:
    # MediaPipe hand landmark indices
    WRIST = 0
    THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
    INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
    MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
    RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
    PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
        )
        self.current_landmarks = None
        self.current_handedness = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self, frame: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[str]]:
        """
        Process a single BGR camera frame.

        Returns
        -------
        annotated_frame : np.ndarray
        features        : 1-D float32 array of shape (63,) or None
        handedness      : 'Left' | 'Right' | None
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        features = None
        handedness = None

        if results.multi_hand_landmarks and results.multi_handedness:
            hand_landmarks = results.multi_hand_landmarks[0]
            hand_info = results.multi_handedness[0]
            handedness = hand_info.classification[0].label

            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing_styles.get_default_hand_landmarks_style(),
                self.mp_drawing_styles.get_default_hand_connections_style(),
            )

            self.current_landmarks = hand_landmarks
            self.current_handedness = handedness
            features = self._extract_features(hand_landmarks)
        else:
            self.current_landmarks = None
            self.current_handedness = None

        return frame, features, handedness

    def get_finger_states(self) -> Optional[List[bool]]:
        """
        Returns [thumb, index, middle, ring, pinky] — True = finger extended.
        """
        if self.current_landmarks is None:
            return None

        lm = self.current_landmarks.landmark
        states = []

        # Thumb: tip vs IP (x-axis because thumb lies horizontal)
        if self.current_handedness == "Right":
            states.append(lm[self.THUMB_TIP].x < lm[self.THUMB_IP].x)
        else:
            states.append(lm[self.THUMB_TIP].x > lm[self.THUMB_IP].x)

        # Four fingers: tip y vs PIP y (smaller y = higher = extended)
        for tip, pip in [
            (self.INDEX_TIP, self.INDEX_PIP),
            (self.MIDDLE_TIP, self.MIDDLE_PIP),
            (self.RING_TIP, self.RING_PIP),
            (self.PINKY_TIP, self.PINKY_PIP),
        ]:
            states.append(lm[tip].y < lm[pip].y)

        return states  # [thumb, index, middle, ring, pinky]

    def recognize_gesture(self) -> Tuple[Optional[str], float]:
        """
        Rule-based ASL gesture recognizer.
        Returns (label, confidence).
        """
        states = self.get_finger_states()
        if states is None:
            return None, 0.0

        lm = self.current_landmarks.landmark
        t, i, m, r, p = states  # thumb, index, middle, ring, pinky

        # ── Numbers ────────────────────────────────────────────────────
        if not t and not i and not m and not r and not p:
            return "0 / O", 0.85
        if not t and i and not m and not r and not p:
            return "1 / D", 0.85
        if not t and i and m and not r and not p:
            return "2 / V", 0.85
        if not t and i and m and r and not p:
            return "3 / W", 0.85
        if not t and i and m and r and p:
            return "4", 0.85
        if t and i and m and r and p:
            return "5 / B", 0.90

        # ── Letters ────────────────────────────────────────────────────
        if not t and not i and not m and not r and p:
            return "I", 0.80

        if t and not i and not m and not r and p:
            return "Y", 0.80

        if t and not i and not m and not r and not p:
            # Distinguish A (fist + thumb side) from Thumbs-Up
            if lm[self.THUMB_TIP].y < lm[self.WRIST].y:
                return "Thumbs Up 👍", 0.90
            return "A", 0.75

        if not t and not i and not m and not r and not p:
            return "S / Fist", 0.75

        if t and i and not m and not r and not p:
            return "L", 0.80

        if not t and i and not m and not r and p:
            return "U / H", 0.75

        # ── Common phrases / emotions ───────────────────────────────────
        if t and not i and not m and not r and not p:
            # Check for thumbs down
            if lm[self.THUMB_TIP].y > lm[self.WRIST].y:
                return "Thumbs Down 👎", 0.90

        if not t and i and m and not r and not p:
            # Check for OK: index-thumb form a circle
            dist = abs(lm[self.THUMB_TIP].x - lm[self.INDEX_TIP].x) + \
                   abs(lm[self.THUMB_TIP].y - lm[self.INDEX_TIP].y)
            if dist < 0.08:
                return "OK 👌", 0.85

        # Flat open palm (B / stop)
        if not t and i and m and r and p and \
                abs(lm[self.INDEX_TIP].y - lm[self.PINKY_TIP].y) < 0.05:
            return "STOP / B", 0.80

        return "Unknown", 0.30

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_features(self, hand_landmarks) -> np.ndarray:
        """Return a 63-D normalised feature vector for ML classification."""
        coords = np.array(
            [[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
            dtype=np.float32,
        )
        # Translate so wrist is at origin
        coords -= coords[0]
        # Scale by wrist-to-middle-MCP distance
        hand_size = np.linalg.norm(coords[9]) + 1e-6
        coords /= hand_size
        return coords.flatten()

    def release(self):
        self.hands.close()
