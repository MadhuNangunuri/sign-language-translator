"""
main.py  —  Sign Language Translator  (Two-Way Communication)
=============================================================

Window 1  (OpenCV)  : Live camera feed with hand landmarks + detected sign
Window 2  (Tkinter) : Conversation panel, sentence builder, TTS / STT controls

MODE A — Deaf / Mute person
    Show hand signs → detected letter builds word → speak sentence via TTS

MODE B — Hearing person
    Click [🎤 Microphone] → speech captured → large text popup for deaf person

Run:
    TK_SILENCE_DEPRECATION=1 python3 main.py
"""

import warnings
warnings.filterwarnings("ignore")          # suppress protobuf / Tk noise

import tkinter as tk
import cv2
import threading
import time

from sign_detector import SignDetector
from classifier import SignClassifier
from tts_engine import TTSEngine
from stt_engine import STTEngine

# ── Palette ────────────────────────────────────────────────────────────────────
BG       = "#0d1117"
PANEL_BG = "#161b22"
ACCENT   = "#58a6ff"
SUCCESS  = "#3fb950"
WARNING  = "#d29922"
DANGER   = "#f85149"
TEXT_FG  = "#e6edf3"
MUTED    = "#8b949e"
DEAF_CLR = "#58a6ff"
HEAR_CLR = "#3fb950"
SIGN_CLR = "#ffa657"
# ───────────────────────────────────────────────────────────────────────────────

CAMERA_POLL_MS  = 33        # ~30 FPS
SIGN_HOLD_SECS  = 1.5
SPACE_SIGNS     = {"STOP / B", "5 / B"}
BACKSPACE_SIGN  = "Thumbs Down 👎"

CV_WIN = "📷 Camera — Sign Language Translator  |  Press Q to quit camera"


class App:

    def __init__(self):
        self.root = tk.Tk()
        self.root.title("Sign Language Translator — Controls & Conversation")
        self.root.configure(bg=BG)
        self.root.geometry("680x700")
        self.root.minsize(500, 500)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        # Components
        self.detector   = SignDetector()
        self.classifier = SignClassifier()
        self.tts        = TTSEngine(rate=145)
        self.stt        = STTEngine()
        self.stt.set_callback(self._on_speech_received)

        # Camera state
        self.cap        = None
        self.running    = False
        self._cam_ready = False
        self._cam_index = 0

        # Sign state
        self.letter_buffer = []
        self.sentence      = ""
        self.current_sign  = None
        self.sign_start    = 0.0
        self.sign_locked   = False

        self._build_ui()
        self._start_camera(0)

    # ═══════════════════════════════════════════════════════════════════
    #  UI
    # ═══════════════════════════════════════════════════════════════════

    def _build_ui(self):
        self.root.rowconfigure(0, weight=0)   # detection info
        self.root.rowconfigure(1, weight=1)   # conversation
        self.root.rowconfigure(2, weight=0)   # toolbar
        self.root.rowconfigure(3, weight=0)   # status
        self.root.columnconfigure(0, weight=1)

        self._build_detection_panel()
        self._build_chat_panel()
        self._build_toolbar()
        self._build_statusbar()

    # ── Detection info panel ───────────────────────────────────────────

    def _build_detection_panel(self):
        top = tk.Frame(self.root, bg=PANEL_BG)
        top.grid(row=0, column=0, sticky="ew", padx=12, pady=(12, 4))
        top.columnconfigure(1, weight=1)
        top.columnconfigure(3, weight=1)

        # Detected sign
        tk.Label(top, text="Detected sign:", bg=PANEL_BG, fg=MUTED,
                 font=("Helvetica", 11)).grid(row=0, column=0, sticky="w", padx=(10,4), pady=6)
        self.detected_var = tk.StringVar(value="—")
        tk.Label(top, textvariable=self.detected_var, bg=PANEL_BG, fg=SIGN_CLR,
                 font=("Helvetica", 20, "bold"), anchor="w").grid(row=0, column=1, sticky="w")

        self.conf_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.conf_var, bg=PANEL_BG, fg=MUTED,
                 font=("Helvetica", 11)).grid(row=0, column=2, sticky="w", padx=(0,20))

        # Building word
        tk.Label(top, text="Word:", bg=PANEL_BG, fg=MUTED,
                 font=("Helvetica", 11)).grid(row=0, column=3, sticky="w", padx=(10,4))
        self.word_var = tk.StringVar(value="")
        tk.Label(top, textvariable=self.word_var, bg=PANEL_BG, fg=ACCENT,
                 font=("Helvetica", 18, "bold"), anchor="w", width=10).grid(row=0, column=4, sticky="w", padx=(0,10))

        # Hold progress bar
        prog_frame = tk.Frame(self.root, bg=BG)
        prog_frame.grid(row=0, column=0, sticky="ew", padx=12)
        self.hold_canvas = tk.Canvas(prog_frame, height=6, bg=PANEL_BG, highlightthickness=0)
        self.hold_canvas.pack(fill="x", pady=(0,4))
        self.hold_bar = self.hold_canvas.create_rectangle(0, 0, 0, 6, fill=ACCENT, width=0)

        # Sentence preview
        sent = tk.Frame(self.root, bg=PANEL_BG)
        sent.grid(row=0, column=0, sticky="ew", padx=12, pady=(0,4))
        sent.columnconfigure(1, weight=1)
        tk.Label(sent, text="Sentence:", bg=PANEL_BG, fg=MUTED,
                 font=("Helvetica", 10)).grid(row=1, column=0, sticky="w", padx=(10,4), pady=4)
        self.sentence_var = tk.StringVar(value="")
        tk.Label(sent, textvariable=self.sentence_var, bg=PANEL_BG, fg=SIGN_CLR,
                 font=("Helvetica", 13, "bold"), anchor="w",
                 wraplength=520, justify="left").grid(row=1, column=1, sticky="ew", padx=(0,10), pady=4)

        # Camera selector
        cam_row = tk.Frame(self.root, bg=BG)
        cam_row.grid(row=0, column=0, sticky="ew", padx=12, pady=(0,4))
        tk.Label(cam_row, text="Camera:", bg=BG, fg=MUTED,
                 font=("Helvetica", 10)).pack(side="left")
        for idx in range(4):
            tk.Button(cam_row, text=f" {idx} ", bg=PANEL_BG, fg=MUTED,
                      activebackground=ACCENT, activeforeground=BG,
                      font=("Helvetica", 10, "bold"), relief="flat",
                      cursor="hand2", padx=6, pady=2,
                      command=lambda i=idx: self._switch_camera(i),
                      ).pack(side="left", padx=3)
        tk.Label(cam_row, text="← 0 = iPhone/external  1+ = built-in Mac",
                 bg=BG, fg=MUTED, font=("Helvetica", 9)).pack(side="left", padx=6)

    # ── Conversation panel ─────────────────────────────────────────────

    def _build_chat_panel(self):
        outer = tk.Frame(self.root, bg=PANEL_BG, relief="flat", bd=2)
        outer.grid(row=1, column=0, sticky="nsew", padx=12, pady=4)
        outer.rowconfigure(0, weight=1)
        outer.columnconfigure(0, weight=1)

        tk.Label(outer, text="💬  CONVERSATION", bg=PANEL_BG, fg=TEXT_FG,
                 font=("Helvetica", 12, "bold"), anchor="w", padx=10,
                 ).grid(row=0, column=0, columnspan=2, sticky="ew", pady=(6,0))

        self.chat_text = tk.Text(
            outer, bg=PANEL_BG, fg=TEXT_FG, font=("Helvetica", 13),
            wrap="word", state="disabled", relief="flat",
            padx=10, pady=6, cursor="arrow",
        )
        self.chat_text.grid(row=1, column=0, sticky="nsew")

        sb = tk.Scrollbar(outer, command=self.chat_text.yview,
                          bg=PANEL_BG, troughcolor=PANEL_BG)
        sb.grid(row=1, column=1, sticky="ns")
        self.chat_text.configure(yscrollcommand=sb.set)

        self.chat_text.tag_configure("deaf_tag",   foreground=DEAF_CLR, font=("Helvetica", 11, "bold"))
        self.chat_text.tag_configure("hear_tag",   foreground=HEAR_CLR, font=("Helvetica", 11, "bold"))
        self.chat_text.tag_configure("deaf_msg",   foreground=TEXT_FG,  font=("Helvetica", 13))
        self.chat_text.tag_configure("hear_msg",   foreground=TEXT_FG,  font=("Helvetica", 13))
        self.chat_text.tag_configure("system_msg", foreground=MUTED,    font=("Helvetica", 10, "italic"))

    # ── Toolbar ────────────────────────────────────────────────────────

    def _build_toolbar(self):
        bar = tk.Frame(self.root, bg=PANEL_BG)
        bar.grid(row=2, column=0, sticky="ew", padx=12, pady=4)
        s = dict(font=("Helvetica", 11, "bold"), relief="flat", bd=0,
                 cursor="hand2", padx=14, pady=8)

        tk.Button(bar, text="▶  Speak Sentence", bg=ACCENT, fg=BG,
                  activebackground="#79b8ff", command=self._speak_sentence, **s,
                  ).pack(side="left", padx=(8,4), pady=6)
        tk.Button(bar, text="🎤  Microphone", bg=SUCCESS, fg=BG,
                  activebackground="#56d364", command=self._start_mic, **s,
                  ).pack(side="left", padx=4, pady=6)
        tk.Button(bar, text="⌫  Backspace", bg=WARNING, fg=BG,
                  activebackground="#e3b341", command=self._backspace, **s,
                  ).pack(side="left", padx=4, pady=6)
        tk.Button(bar, text="🗑  Clear", bg=DANGER, fg="#fff",
                  activebackground="#ff7b72", command=self._clear_all, **s,
                  ).pack(side="left", padx=4, pady=6)
        tk.Button(bar, text="⚙ Train", bg=PANEL_BG, fg=MUTED,
                  activebackground="#21262d", command=self._train_model, **s,
                  ).pack(side="right", padx=(4,8), pady=6)
        tk.Button(bar, text="📁 Collect", bg=PANEL_BG, fg=MUTED,
                  activebackground="#21262d", command=self._open_data_collector, **s,
                  ).pack(side="right", padx=4, pady=6)

    # ── Status bar ─────────────────────────────────────────────────────

    def _build_statusbar(self):
        sb = tk.Frame(self.root, bg="#010409")
        sb.grid(row=3, column=0, sticky="ew")
        self.status_var = tk.StringVar(value="Starting…")
        tk.Label(sb, textvariable=self.status_var, bg="#010409", fg=MUTED,
                 font=("Helvetica", 9), anchor="w", padx=10).pack(side="left")
        model_txt = "ML model loaded ✓" if self.classifier.is_loaded() \
                    else "Rule-based mode"
        tk.Label(sb, text=model_txt, bg="#010409",
                 fg=SUCCESS if self.classifier.is_loaded() else WARNING,
                 font=("Helvetica", 9), padx=10).pack(side="right")

    # ═══════════════════════════════════════════════════════════════════
    #  Camera  (OpenCV window — reliable on macOS)
    # ═══════════════════════════════════════════════════════════════════

    def _start_camera(self, index: int = 0):
        if self.cap:
            self.cap.release()
            self.cap = None
        self._cam_ready = False
        self._cam_index = index
        self.status_var.set(f"Opening camera {index}…")
        threading.Thread(target=self._open_camera_bg,
                         args=(index,), daemon=True).start()
        self.root.after(500, self._poll_camera)

    def _open_camera_bg(self, index: int):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            for _ in range(5):           # drain stale frames
                cap.read()
            self.cap = cap
            self._cam_ready = True
        else:
            self._cam_ready = False

    def _poll_camera(self):
        """Runs on main thread via root.after — processes one frame per call."""
        if not self.running:
            return

        if self._cam_ready and self.cap and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret and frame is not None:
                frame = cv2.flip(frame, 1)

                # Sign detection
                sign, conf = None, 0.0
                try:
                    frame, features, _ = self.detector.process(frame)
                    sign, conf = self.classifier.predict(features)
                    if sign is None or conf < 0.70:
                        sign, conf = self.detector.recognize_gesture()
                    self._handle_sign(sign, conf)
                except Exception:
                    pass

                # Overlay info on camera frame
                self._draw_overlay(frame, sign, conf)

                # Display via OpenCV window (this ALWAYS works)
                cv2.imshow(CV_WIN, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == ord('Q'):
                    self._on_close()
                    return

                # Update Tkinter sign readout
                if sign and sign != "Unknown":
                    self.detected_var.set(sign)
                    self.conf_var.set(f"  {conf*100:.0f}%")
                else:
                    self.detected_var.set("—")
                    self.conf_var.set("")
            else:
                self.status_var.set("⚠ Empty frame — reconnecting…")
                self._cam_ready = False
                if self.cap:
                    self.cap.release()
                    self.cap = None
                self.root.after(2000, lambda: self._start_camera(self._cam_index))
                return
        elif not self._cam_ready and self.cap is None:
            self.status_var.set(f"Connecting to camera {self._cam_index}…")

        self.root.after(CAMERA_POLL_MS, self._poll_camera)

    def _draw_overlay(self, frame, sign, conf):
        """Draw sign info overlay on the cv2 frame."""
        h, w = frame.shape[:2]
        # Semi-transparent dark bar at top
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 70), (13, 17, 23), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        if sign and sign != "Unknown":
            cv2.putText(frame, f"{sign}  ({conf*100:.0f}%)",
                        (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 166, 87), 2)
        else:
            cv2.putText(frame, "Show a hand sign...",
                        (12, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (139, 148, 158), 2)

        word = "".join(self.letter_buffer)
        if word:
            cv2.putText(frame, f"Word: {word}",
                        (12, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (88, 166, 255), 2)

    def _switch_camera(self, index: int):
        cv2.destroyAllWindows()
        self.status_var.set(f"Switching to camera {index}…")
        self._start_camera(index)

    # ═══════════════════════════════════════════════════════════════════
    #  Sign → Text logic
    # ═══════════════════════════════════════════════════════════════════

    def _handle_sign(self, sign, conf):
        now = time.time()
        if sign is None or conf < 0.60 or sign == "Unknown":
            self.current_sign = None
            self.sign_locked  = False
            self.sign_start   = 0.0
            self._update_hold_bar(0.0)
            return

        if sign != self.current_sign:
            self.current_sign = sign
            self.sign_start   = now
            self.sign_locked  = False

        elapsed  = now - self.sign_start
        progress = min(elapsed / SIGN_HOLD_SECS, 1.0)
        self._update_hold_bar(progress)

        if elapsed >= SIGN_HOLD_SECS and not self.sign_locked:
            self.sign_locked = True
            self._register_sign(sign)

    def _update_hold_bar(self, progress: float):
        w     = self.hold_canvas.winfo_width() or 600
        bar_w = int(w * progress)
        color = SUCCESS if progress >= 1.0 else ACCENT
        self.hold_canvas.coords(self.hold_bar, 0, 0, bar_w, 6)
        self.hold_canvas.itemconfigure(self.hold_bar, fill=color)

    def _register_sign(self, sign: str):
        if sign == BACKSPACE_SIGN:
            self._backspace(); return
        if sign in SPACE_SIGNS:
            self._commit_word(); return

        label = sign.split("/")[0].strip()
        if len(label) == 1:
            self.letter_buffer.append(label)
            self.word_var.set("".join(self.letter_buffer))
            self._append_chat("system_msg", f"  ↳ letter: {label}")
        else:
            self._commit_word()
            self.sentence += sign + " "
            self.sentence_var.set(self.sentence)

    def _commit_word(self):
        if not self.letter_buffer:
            return
        word = "".join(self.letter_buffer)
        self.sentence += word + " "
        self.letter_buffer.clear()
        self.word_var.set("")
        self.sentence_var.set(self.sentence)
        self._append_chat("system_msg", f"  ↳ word: [{word}]")

    # ═══════════════════════════════════════════════════════════════════
    #  Toolbar actions
    # ═══════════════════════════════════════════════════════════════════

    def _speak_sentence(self):
        self._commit_word()
        text = self.sentence.strip()
        if not text:
            self.status_var.set("Nothing to speak yet."); return
        self._append_chat("deaf_tag", "🤟 Deaf/Mute Person:")
        self._append_chat("deaf_msg", f"  {text}\n")
        self.tts.speak(text)
        self.sentence = ""
        self.sentence_var.set("")
        self.status_var.set(f'Speaking: "{text}"')

    def _start_mic(self):
        if self.stt._listening:
            self.status_var.set("Already listening…"); return
        self.status_var.set("🎤 Listening…")
        self._append_chat("system_msg", "🎤 Microphone active — speak now…\n")
        self.stt.listen_once()

    def _on_speech_received(self, text: str):
        self.root.after(0, self._show_speech, text)

    def _show_speech(self, text: str):
        self._append_chat("hear_tag", "🗣 Hearing Person:")
        self._append_chat("hear_msg", f"  {text}\n")
        self.status_var.set("Speech captured.")
        self._show_speech_popup(text)

    def _show_speech_popup(self, text: str):
        pop = tk.Toplevel(self.root)
        pop.title("Message from Hearing Person")
        pop.configure(bg=BG)
        pop.geometry("700x280")
        pop.attributes("-topmost", True)
        tk.Label(pop, text="🗣  Message for You:", bg=BG, fg=HEAR_CLR,
                 font=("Helvetica", 16, "bold")).pack(pady=(16,8))
        tk.Label(pop, text=text, bg=PANEL_BG, fg=TEXT_FG,
                 font=("Helvetica", 28, "bold"), wraplength=640,
                 justify="center", padx=20, pady=20,
                 ).pack(fill="both", expand=True, padx=20)
        tk.Button(pop, text="✓ Got it", bg=HEAR_CLR, fg=BG,
                  font=("Helvetica", 13, "bold"), relief="flat",
                  padx=20, pady=8, cursor="hand2", command=pop.destroy,
                  ).pack(pady=12)

    def _backspace(self):
        if self.letter_buffer:
            self.letter_buffer.pop()
            self.word_var.set("".join(self.letter_buffer))
        elif self.sentence:
            parts = self.sentence.rstrip().rsplit(" ", 1)
            self.sentence = parts[0] + " " if len(parts) > 1 else ""
            self.sentence_var.set(self.sentence)

    def _clear_all(self):
        self.letter_buffer.clear()
        self.sentence = ""
        self.word_var.set("")
        self.sentence_var.set("")
        self.detected_var.set("—")
        self.conf_var.set("")
        self._clear_chat()
        self.status_var.set("Cleared.")

    def _open_data_collector(self):
        import subprocess, sys, os
        subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "collect_data.py")])

    def _train_model(self):
        import subprocess, sys, os
        subprocess.Popen([sys.executable, os.path.join(os.path.dirname(__file__), "train_model.py")])
        self.status_var.set("Training launched — check terminal.")

    # ═══════════════════════════════════════════════════════════════════
    #  Chat helpers
    # ═══════════════════════════════════════════════════════════════════

    def _append_chat(self, tag: str, text: str):
        self.chat_text.configure(state="normal")
        self.chat_text.insert("end", text + "\n", tag)
        self.chat_text.see("end")
        self.chat_text.configure(state="disabled")

    def _clear_chat(self):
        self.chat_text.configure(state="normal")
        self.chat_text.delete("1.0", "end")
        self.chat_text.configure(state="disabled")

    # ═══════════════════════════════════════════════════════════════════
    #  Lifecycle
    # ═══════════════════════════════════════════════════════════════════

    def _on_close(self):
        self.running = False
        cv2.destroyAllWindows()
        if self.cap:
            self.cap.release()
        self.detector.release()
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self):
        self.running = True
        self._append_chat("system_msg",
            "Welcome to Sign Language Translator!\n"
            "  • A camera window will open — hold a sign for 1.5 s to register a letter.\n"
            "  • STOP/B sign = space  |  👎 Thumbs Down = backspace.\n"
            "  • Press [▶ Speak Sentence] to speak the sentence via audio.\n"
            "  • Hearing person: click [🎤 Microphone] to speak.\n"
        )
        self.root.mainloop()


if __name__ == "__main__":
    App().run()
