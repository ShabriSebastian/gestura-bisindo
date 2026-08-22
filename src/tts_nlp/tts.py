"""Text-to-speech abstraction with a gTTS backend.

Backends are swappable (TTSManager(backend=...)) so Phase 5 can plug in
Android TTS without touching callers.
"""

import subprocess
import sys
import tempfile
import threading
import uuid
from abc import ABC, abstractmethod
from pathlib import Path


class TTSBackend(ABC):
    @abstractmethod
    def speak(self, text: str) -> None:
        """Speak text without blocking (fires a background thread)."""

    @abstractmethod
    def stop(self) -> None:
        """Stop any in-progress playback."""

    @property
    @abstractmethod
    def is_speaking(self) -> bool: ...


class GTTSBackend(TTSBackend):
    """Google TTS (Indonesian) played through a local audio player.

    Playback uses `afplay`, which is macOS-only. For Linux swap player_cmd to
    e.g. ["mpg123"]; on Android (Phase 5) replace this backend entirely with
    the platform TTS engine.
    """

    player_cmd = ["afplay"]

    def __init__(self, lang: str = "id"):
        self.lang = lang
        self._lock = threading.Lock()
        self._speaking = False
        self._proc: subprocess.Popen | None = None

    def speak(self, text: str) -> None:
        if not text.strip():
            return
        with self._lock:
            if self._speaking:
                return  # no interrupt, no queue — caller retries later
            self._speaking = True
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text: str) -> None:
        tmp = Path(tempfile.gettempdir()) / f"gestura_tts_{uuid.uuid4().hex}.mp3"
        try:
            self._synthesize(text, tmp)
            self._proc = subprocess.Popen(
                [*self.player_cmd, str(tmp)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            self._proc.wait()
        except Exception as e:
            print(f"WARNING: TTS failed: {e}", file=sys.stderr)
        finally:
            tmp.unlink(missing_ok=True)
            self._proc = None
            with self._lock:
                self._speaking = False

    def _synthesize(self, text: str, path: Path) -> None:
        """Generate the audio file (separate method so tests can stub it)."""
        from gtts import gTTS  # imported lazily; needs network at call time

        gTTS(text=text, lang=self.lang).save(str(path))

    def stop(self) -> None:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            proc.terminate()

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._speaking


class NullTTSBackend(TTSBackend):
    """Silent backend for --no-tts: correction flow runs, nothing is spoken."""

    def speak(self, text: str) -> None:
        pass

    def stop(self) -> None:
        pass

    @property
    def is_speaking(self) -> bool:
        return False


class TTSManager:
    """Thin wrapper holding the active backend (swappable at construction)."""

    def __init__(self, backend: TTSBackend | None = None):
        self.backend = backend if backend is not None else GTTSBackend()

    def speak(self, text: str) -> None:
        self.backend.speak(text)

    def stop(self) -> None:
        self.backend.stop()

    @property
    def is_speaking(self) -> bool:
        return self.backend.is_speaking
