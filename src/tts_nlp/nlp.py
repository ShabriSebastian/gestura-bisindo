"""Indonesian spell correction.

pyspellchecker has no built-in Indonesian dictionary, so the corrector loads
the open hermitdave/FrequencyWords Indonesian 50k word-frequency list
(downloaded once, cached under models/). Correction is best-effort: when
uncertain, the word is never changed.
"""

import sys
import urllib.request
from pathlib import Path

from spellchecker import SpellChecker

import config

DICT_URL = (
    "https://raw.githubusercontent.com/hermitdave/FrequencyWords/"
    "master/content/2018/id/id_50k.txt"
)
DEFAULT_DICT_PATH = config.PROJECT_ROOT / "models" / "id_frequency_50k.txt"
MAX_EDIT_DISTANCE = 2


def levenshtein(a: str, b: str) -> int:
    """Edit distance between two strings (pure-Python, two-row DP)."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a  # b is the shorter string; rows have len(b)+1 entries
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i]
        for j, cb in enumerate(b, start=1):
            cur.append(min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + (ca != cb),  # substitution
            ))
        prev = cur
    return prev[-1]


def _restore_case(original: str, corrected: str) -> str:
    if original.isupper():
        return corrected.upper()
    if original.istitle():
        return corrected.title()
    return corrected


class IndonesianCorrector:
    def __init__(self, dict_path: Path = DEFAULT_DICT_PATH, auto_download: bool = True):
        self._spell: SpellChecker | None = None
        try:
            if not dict_path.exists():
                if not auto_download:
                    raise FileNotFoundError(dict_path)
                self._download(dict_path)
            frequencies = self._parse(dict_path)
            spell = SpellChecker(language=None, case_sensitive=False)
            spell.word_frequency.load_json(frequencies)
            self._spell = spell
        except Exception as e:
            print(
                f"WARNING: Indonesian dictionary unavailable ({e}); "
                "spell correction disabled (pass-through).",
                file=sys.stderr,
            )

    @staticmethod
    def _download(dict_path: Path) -> None:
        print(f"Downloading Indonesian dictionary to {dict_path} ...", file=sys.stderr)
        dict_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = dict_path.with_suffix(".part")
        urllib.request.urlretrieve(DICT_URL, tmp)
        tmp.replace(dict_path)

    @staticmethod
    def _parse(dict_path: Path) -> dict[str, int]:
        """Parse 'word count' lines into a frequency dict."""
        frequencies: dict[str, int] = {}
        with open(dict_path, encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit():
                    frequencies[parts[0].lower()] = int(parts[1])
        if not frequencies:
            raise ValueError(f"no entries parsed from {dict_path}")
        return frequencies

    @property
    def available(self) -> bool:
        return self._spell is not None

    def correct(self, text: str) -> str:
        """Spell-correct each word; preserves spaces and casing.

        Only applies a candidate within Levenshtein distance 2; otherwise the
        original word is kept unchanged.
        """
        if self._spell is None:
            return text
        return " ".join(self._correct_word(word) for word in text.split(" "))

    def _correct_word(self, word: str) -> str:
        lower = word.lower()
        if not lower or not lower.isalpha() or lower in self._spell:
            return word
        candidates = self._spell.candidates(lower)
        if not candidates:
            return word
        scored = [
            (levenshtein(lower, cand), -self._spell.word_frequency[cand], cand)
            for cand in candidates
        ]
        distance, _, best = min(scored)
        if distance > MAX_EDIT_DISTANCE:
            return word
        return _restore_case(word, best)
