"""
tts_engine.py
-------------
Thread-safe Text-to-Speech engine.
Uses macOS built-in `say` command (no extra dependencies).
Falls back to pyttsx3 on other platforms.
"""

import threading
import queue
import subprocess
import sys


class TTSEngine:
    def __init__(self, rate: int = 150, volume: float = 1.0):
        self._queue: queue.Queue = queue.Queue()
        self._rate = rate
        self._volume = volume
        self._use_say = sys.platform == "darwin"

        if not self._use_say:
            try:
                import pyttsx3
                self._engine = pyttsx3.init()
                self._engine.setProperty("rate", rate)
                self._engine.setProperty("volume", volume)
            except Exception:
                self._engine = None
        else:
            self._engine = None

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    # ------------------------------------------------------------------

    def speak(self, text: str):
        """Queue text for speech. Non-blocking."""
        if text and text.strip():
            self._queue.put(text.strip())

    def set_rate(self, rate: int):
        self._rate = rate
        if self._engine:
            self._engine.setProperty("rate", rate)

    def set_volume(self, volume: float):
        self._volume = max(0.0, min(1.0, volume))
        if self._engine:
            self._engine.setProperty("volume", self._volume)

    # ------------------------------------------------------------------

    def _worker(self):
        while True:
            text = self._queue.get()
            try:
                if self._use_say:
                    # macOS built-in TTS — rate is words-per-minute
                    subprocess.run(
                        ["say", "-r", str(self._rate), text],
                        check=False,
                    )
                elif self._engine:
                    self._engine.say(text)
                    self._engine.runAndWait()
            except Exception:
                pass
            finally:
                self._queue.task_done()
