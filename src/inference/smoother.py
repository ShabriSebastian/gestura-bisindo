"""Rolling prediction smoothing for the static gesture branch."""

from collections import Counter, deque


class RollingPredictor:
    """Majority vote over the last `window` (label, confidence) predictions.

    rolling_confidence divides by `window` (not the current fill), so a
    freshly-reset buffer cannot reach the confirmation threshold early.
    """

    def __init__(self, window: int = 10):
        self.window = window
        self._buffer: deque[tuple[str, float]] = deque(maxlen=window)

    def push(self, label: str, confidence: float) -> None:
        self._buffer.append((label, confidence))

    @property
    def dominant_label(self) -> str:
        """Most common label in the buffer; ties broken by most recent. '' if empty."""
        if not self._buffer:
            return ""
        counts = Counter(label for label, _ in self._buffer)
        best_count = max(counts.values())
        for label, _ in reversed(self._buffer):
            if counts[label] == best_count:
                return label
        return ""  # unreachable

    @property
    def rolling_confidence(self) -> float:
        """Fraction of the full window occupied by the dominant label."""
        if not self._buffer:
            return 0.0
        dominant = self.dominant_label
        count = sum(1 for label, _ in self._buffer if label == dominant)
        return count / self.window

    @property
    def mean_confidence_of_dominant(self) -> float:
        dominant = self.dominant_label
        confs = [conf for label, conf in self._buffer if label == dominant]
        return sum(confs) / len(confs) if confs else 0.0

    def reset(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)
