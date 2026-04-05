# Sign Language Translator — Two-Way Communication System

A real-time sign language translator that enables two-way communication between deaf/mute and hearing people.

- **Deaf/Mute → Hearing**: Show ASL hand signs to the camera → letters build into words → spoken aloud via Text-to-Speech
- **Hearing → Deaf/Mute**: Speak into the microphone → speech converted to text → displayed as large text on screen

---

## Demo

| Feature | Description |
|---------|-------------|
| Hand Detection | MediaPipe detects 21 hand landmarks in real time |
| Sign Recognition | RandomForest ML classifier — 98.9% accuracy on A–Z |
| Text-to-Speech | Speaks completed sentences aloud (macOS built-in) |
| Speech-to-Text | Captures speech and displays it as large readable text |
| Two-Way Chat | Full conversation history for both parties |

---

## How It Works

```
Deaf/Mute Person                    Hearing Person
─────────────────                   ───────────────
Shows hand sign                     Speaks into mic
      ↓                                   ↓
MediaPipe detects                   Google STT converts
hand landmarks                      speech to text
      ↓                                   ↓
ML model classifies                 Large text popup
the sign                            shown on screen
      ↓
Text displayed +
spoken via TTS
```

---

## Project Structure

```
sign_language_translator/
├── main.py              # Main application (OpenCV camera + Tkinter controls)
├── sign_detector.py     # MediaPipe hand landmark detection & feature extraction
├── classifier.py        # RandomForest ML sign classifier
├── tts_engine.py        # Text-to-Speech engine (macOS say command)
├── stt_engine.py        # Speech-to-Text engine (Google STT)
├── collect_data.py      # Data collection utility for training
├── train_model.py       # Model training script
├── requirements.txt     # Python dependencies
└── .gitignore
```

---

## Installation

### Prerequisites
- Python 3.9+
- macOS (tested on macOS Sequoia, Apple M4)
- Webcam or iPhone via Continuity Camera

### Install Dependencies

```bash
pip3 install -r requirements.txt
```

> **Note:** Use `mediapipe==0.10.14` specifically — newer versions removed the `solutions` API.

---

## Usage

### Step 1 — Collect Training Data

```bash
python3 collect_data.py --cam 0
```

- Press **A–Z** or **0–9** to start collecting 60 samples for that sign
- Show the sign clearly to the camera while it collects
- Press **Q** to quit when done

> If camera 0 is your iPhone (Continuity Camera), disconnect it first or use `--cam 1`.

### Step 2 — Train the Model

```bash
python3 train_model.py
```

Trains a RandomForest classifier on your collected data and saves the model to `models/`.

### Step 3 — Run the App

```bash
TK_SILENCE_DEPRECATION=1 python3 main.py
```

Two windows will open:
- **OpenCV window** — live camera feed with hand landmarks and detected sign
- **Tkinter window** — conversation history and controls

---

## App Controls

### Sign Mode (Deaf/Mute Person)
| Action | How |
|--------|-----|
| Register a letter | Hold a sign steady for **1.5 seconds** |
| Add a space | Show **STOP / open hand (B)** sign |
| Backspace | Show **Thumbs Down 👎** sign |
| Speak sentence | Click **▶ Speak Sentence** button |

### Speech Mode (Hearing Person)
| Action | How |
|--------|-----|
| Speak to deaf person | Click **🎤 Microphone** → speak clearly |
| Text appears | Large popup shown for the deaf person to read |

### Camera Selector
If the camera shows blank, use the **0 / 1 / 2 / 3** buttons in the app to switch camera index.

---

## Improving Accuracy

To improve recognition accuracy:
1. Collect more samples per sign (100+ recommended)
2. Collect in different lighting conditions
3. Vary hand angles and distances from camera
4. Re-run `train_model.py` after adding more data

---

## Supported Signs

After training, the classifier recognises all signs you collected data for.
The built-in rule-based fallback recognises:

| Sign | Gesture |
|------|---------|
| 0–5 | Finger counting |
| A | Fist |
| B / STOP | Flat open palm |
| D / 1 | Index finger up |
| I | Pinky up |
| L | Thumb + index L-shape |
| V / 2 | Peace sign |
| Y | Thumb + pinky out |
| Thumbs Up 👍 | Thumb pointing up |
| Thumbs Down 👎 | Thumb pointing down (= backspace) |

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| opencv-python | ≥ 4.8 | Camera capture & display |
| mediapipe | 0.10.14 | Hand landmark detection |
| scikit-learn | ≥ 1.3 | RandomForest classifier |
| Pillow | ≥ 10.0 | Image processing |
| SpeechRecognition | ≥ 3.10 | Speech-to-text |
| pandas | ≥ 2.0 | Data handling |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Camera blank | Click camera buttons 0/1/2/3 in the app |
| Camera stuck on iPhone | Disconnect Continuity Camera or use `--cam 1` |
| `mediapipe` has no `solutions` | Run `pip3 install mediapipe==0.10.14` |
| macOS crash on startup | Run `pip3 install "pyobjc==10.3.1" --force-reinstall` |
| No speech recognition | Check microphone permission for Terminal/VS Code |

---

## Built With

- [MediaPipe](https://mediapipe.dev/) — Hand landmark detection
- [OpenCV](https://opencv.org/) — Camera capture and display
- [scikit-learn](https://scikit-learn.org/) — Machine learning
- [SpeechRecognition](https://pypi.org/project/SpeechRecognition/) — Speech-to-text

---

## Author

**Madhu Nangunuri** — [GitHub](https://github.com/MadhuNangunuri)
