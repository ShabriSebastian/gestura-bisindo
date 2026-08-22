"""TTS + NLP layer: spell correction and speech for confirmed text."""

from src.tts_nlp.nlp import IndonesianCorrector
from src.tts_nlp.tts import GTTSBackend, NullTTSBackend, TTSBackend, TTSManager


class TextProcessor:
    """Facade over spell correction + TTS, the unit demo.py interacts with."""

    def __init__(self, tts_backend: TTSBackend | None = None):
        self.corrector = IndonesianCorrector()
        self.tts = TTSManager(tts_backend)

    def correct(self, text: str) -> str:
        return self.corrector.correct(text)

    def speak(self, text: str) -> None:
        self.tts.speak(text)

    def stop(self) -> None:
        self.tts.stop()

    @property
    def is_speaking(self) -> bool:
        return self.tts.is_speaking


__all__ = [
    "TextProcessor",
    "TTSBackend",
    "TTSManager",
    "GTTSBackend",
    "NullTTSBackend",
    "IndonesianCorrector",
]
