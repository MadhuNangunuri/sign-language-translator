"""
stt_engine.py
-------------
Speech-to-Text engine using SpeechRecognition + Google Web API (free).
Runs in a background thread and calls a callback with the transcript.
"""

import threading
from typing import Callable, Optional
import speech_recognition as sr


class STTEngine:
    def __init__(self, callback: Optional[Callable[[str], None]] = None):
        self.callback = callback
        self._recognizer = sr.Recognizer()
        self._recognizer.energy_threshold = 300
        self._recognizer.dynamic_energy_threshold = True
        self._listening = False
        self._thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------

    def set_callback(self, callback: Callable[[str], None]):
        self.callback = callback

    def listen_once(self):
        """Start a single-shot listen in a background thread."""
        if self._listening:
            return
        self._thread = threading.Thread(target=self._listen_once_worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._listening = False

    # ------------------------------------------------------------------

    def _listen_once_worker(self):
        self._listening = True
        try:
            with sr.Microphone() as source:
                self._recognizer.adjust_for_ambient_noise(source, duration=0.5)
                audio = self._recognizer.listen(source, timeout=8, phrase_time_limit=10)

            text = self._recognizer.recognize_google(audio)
            if text and self.callback:
                self.callback(text)

        except sr.WaitTimeoutError:
            if self.callback:
                self.callback("[No speech detected]")
        except sr.UnknownValueError:
            if self.callback:
                self.callback("[Could not understand speech]")
        except sr.RequestError as e:
            if self.callback:
                self.callback(f"[Mic error: {e}]")
        except OSError:
            if self.callback:
                self.callback("[No microphone found]")
        finally:
            self._listening = False
