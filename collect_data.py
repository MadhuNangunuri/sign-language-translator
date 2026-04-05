"""
collect_data.py
---------------
Interactive data-collection utility for training the sign classifier.

Usage
-----
    python collect_data.py

Controls
--------
  Press the key shown on screen (A-Z, 0-9) to save 30 frames for that sign.
  Press Q to quit.

Data is saved to  data/sign_data.csv
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import csv
import time
import threading

DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
DATA_FILE = os.path.join(DATA_DIR, "sign_data.csv")
FRAMES_PER_SIGN = 60    # samples collected per trigger

os.makedirs(DATA_DIR, exist_ok=True)


def extract_features(hand_landmarks) -> np.ndarray:
    coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark],
                      dtype=np.float32)
    coords -= coords[0]
    scale = np.linalg.norm(coords[9]) + 1e-6
    coords /= scale
    return coords.flatten()


def try_open_camera(idx: int, timeout: float = 4.0):
    """Open a camera index in a thread with a timeout. Returns cap or None."""
    result = [None]

    def _open():
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                result[0] = cap
                return
        cap.release()

    t = threading.Thread(target=_open, daemon=True)
    t.start()
    t.join(timeout=timeout)
    return result[0]


def open_camera():
    """Try camera indices 0-3 with a timeout each."""
    for idx in range(4):
        print(f"  Trying camera {idx}…", end=" ", flush=True)
        cap = try_open_camera(idx, timeout=8.0)
        if cap:
            print(f"OK  (use --cam {idx} to skip scan next time)")
            return cap
        print("skipped (timeout or unavailable)")
    return None


def main():
    import sys
    # Allow  python3 collect_data.py --cam 1  to skip scan
    cam_idx = None
    if "--cam" in sys.argv:
        try:
            cam_idx = int(sys.argv[sys.argv.index("--cam") + 1])
        except (IndexError, ValueError):
            pass

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.7,
                           min_tracking_confidence=0.5)

    if cam_idx is not None:
        cap = cv2.VideoCapture(cam_idx)
    else:
        print("Scanning for available cameras…")
        cap = open_camera()

    if cap is None or not cap.isOpened():
        print("ERROR: No working camera found.")
        print("Try:  python3 collect_data.py --cam 1")
        return

    collecting  = False
    current_label = ""
    collected   = 0

    # Load existing labels
    existing_labels = set()
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r") as f:
            reader = csv.reader(f)
            for row in reader:
                if row:
                    existing_labels.add(row[0])

    print(f"\nData collector ready.  Saving to: {DATA_FILE}")
    print(f"Existing labels: {sorted(existing_labels) or 'none yet'}")
    print("Press any letter (A-Z) or digit (0-9) to start collecting.")
    print("Press Q to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        frame = cv2.flip(frame, 1)
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        features = None
        if result.multi_hand_landmarks:
            hl = result.multi_hand_landmarks[0]
            mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)
            features = extract_features(hl)

        # Overlay
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 60), (13, 17, 23), -1)
        frame = cv2.addWeighted(overlay, 0.7, frame, 0.3, 0)

        if collecting:
            msg = f"Collecting [{current_label}]  {collected}/{FRAMES_PER_SIGN}"
            cv2.putText(frame, msg, (10, 38),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 100), 2)
            if features is not None:
                with open(DATA_FILE, "a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([current_label] + features.tolist())
                collected += 1
                if collected >= FRAMES_PER_SIGN:
                    collecting = False
                    print(f"  ✓ Collected {FRAMES_PER_SIGN} samples for [{current_label}]")
        else:
            cv2.putText(frame, "Press A-Z / 0-9 to collect  |  Q = quit",
                        (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (139, 148, 158), 2)

        cv2.imshow("Sign Language — Data Collector", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q") or key == ord("Q"):
            break

        # 255 means no key was pressed — skip
        if not collecting and key != 255:
            ch = chr(key).upper()
            if ch.isalpha() or ch.isdigit():
                current_label = ch
                collected     = 0
                collecting    = True
                print(f"  → Starting collection for [{ch}] …")

    cap.release()
    cv2.destroyAllWindows()
    hands.close()

    # Summary
    if os.path.exists(DATA_FILE):
        counts: dict = {}
        with open(DATA_FILE) as f:
            for row in csv.reader(f):
                if row:
                    counts[row[0]] = counts.get(row[0], 0) + 1
        print("\nDataset summary:")
        for label, cnt in sorted(counts.items()):
            print(f"  {label}: {cnt} samples")
        print(f"\nTotal: {sum(counts.values())} samples across {len(counts)} classes.")


if __name__ == "__main__":
    main()
