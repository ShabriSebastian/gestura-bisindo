"""Stateful real-time inference engine.

UI-agnostic: consumes (2, 21, 3) normalized world landmarks per frame
(as produced by hands.HandDetector — the distribution the models trained on)
and emits an EngineOutput. No OpenCV or MediaPipe imports here.
"""

import time
from collections import deque
from dataclasses import dataclass

import joblib
import numpy as np

import config
from src.features import extract_dynamic_features, extract_static_features
from src.inference.smoother import RollingPredictor
from src.models import MODE_MODELS, MODEL_REGISTRY, model_filename

MODELS_DIR = config.PROJECT_ROOT / "models"
NO_HANDS_SPACE_S = 2.0
MOTION_WINDOW = 5
VOTE_WINDOW = 10

MISSING_MODELS_MSG = (
    "No trained models found. Run: python train.py --mode all --model all "
    "(or generate dummy data first with: python generate_dummy_data.py)"
)


@dataclass
class EngineOutput:
    mode: str                   # 'idle' | 'static' | 'dynamic'
    predicted_label: str        # current top prediction, '' if idle / unavailable
    display_confidence: float   # static: rolling_confidence; dynamic: raw conf
    confirmed: bool             # True only on the frame a letter was appended
    confirmed_label: str        # that letter, '' otherwise
    text_buffer: str            # accumulated text
    motion_score: float         # smoothed motion score
    dynamic_buffer_fill: float  # len(dynamic_frame_buffer) / SEQ_LEN


def _load_model(name: str, mode: str):
    path = MODELS_DIR / model_filename(name, mode)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {MISSING_MODELS_MSG}")
    return MODEL_REGISTRY[name].load(path)


def _load_encoder(mode: str):
    path = MODELS_DIR / f"label_encoder_{mode}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. {MISSING_MODELS_MSG}")
    return joblib.load(path)


class GesturaEngine:
    def __init__(
        self,
        static_model: str = "rf",
        dynamic_model: str = "tcn",
        motion_threshold: float = 0.03,
        confirm_frames: int = 8,
        confirm_confidence: float = 0.70,
        dynamic_confidence: float = 0.80,
        confirm_cooldown: float = 1.5,
    ):
        if static_model not in MODE_MODELS["static"]:
            raise ValueError(f"static_model must be one of {MODE_MODELS['static']}")
        if dynamic_model not in MODE_MODELS["dynamic"]:
            raise ValueError(f"dynamic_model must be one of {MODE_MODELS['dynamic']}")

        self.motion_threshold = motion_threshold
        self.confirm_frames = confirm_frames
        self.confirm_confidence = confirm_confidence
        self.dynamic_confidence = dynamic_confidence
        self.confirm_cooldown = confirm_cooldown

        self._static_model = _load_model(static_model, "static")
        self._dynamic_model = _load_model(dynamic_model, "dynamic")
        self._static_labels = list(_load_encoder("static").classes_)
        self._dynamic_labels = list(_load_encoder("dynamic").classes_)

        self.reset_state()

    # --- state management ------------------------------------------------

    def reset_state(self) -> None:
        """Reset all buffers and timers; loaded models are kept."""
        self.prev_landmarks: np.ndarray | None = None
        self.motion_buffer: deque[float] = deque(maxlen=MOTION_WINDOW)
        self.static_pred_buffer = RollingPredictor(window=VOTE_WINDOW)
        self.dynamic_frame_buffer: deque[np.ndarray] = deque(maxlen=config.SEQ_LEN)
        self.dynamic_motion_buffer: deque[float] = deque(maxlen=config.SEQ_LEN)
        self.last_confirmed_time = float("-inf")
        self.no_hands_since: float | None = None
        self.text_buffer = ""
        self.current_mode = "idle"
        self._last_dynamic_pred: tuple[str, float] = ("", 0.0)

    def backspace(self) -> None:
        self.text_buffer = self.text_buffer[:-1]

    def clear_text(self) -> None:
        self.text_buffer = ""

    def _clear_dynamic_buffers(self) -> None:
        self.dynamic_frame_buffer.clear()
        self.dynamic_motion_buffer.clear()
        self._last_dynamic_pred = ("", 0.0)

    # --- per-frame processing ----------------------------------------------

    def process_frame(
        self, landmarks: np.ndarray | None, timestamp: float | None = None
    ) -> EngineOutput:
        """Process one frame of (2, 21, 3) normalized landmarks (None = no hands).

        `timestamp` (seconds, monotonic) is injectable for testing; defaults
        to time.monotonic().
        """
        now = time.monotonic() if timestamp is None else timestamp

        if landmarks is None:
            return self._idle_step(now)

        landmarks = np.asarray(landmarks, dtype=np.float32)
        self.no_hands_since = None

        # Motion: mean landmark displacement vs previous frame, smoothed over
        # the last MOTION_WINDOW frames.
        if self.prev_landmarks is not None:
            motion = float(
                np.linalg.norm(landmarks - self.prev_landmarks, axis=-1).mean()
            )
        else:
            motion = 0.0
        self.prev_landmarks = landmarks
        self.motion_buffer.append(motion)
        smoothed = float(np.mean(self.motion_buffer))

        if smoothed < self.motion_threshold:
            return self._static_step(landmarks, smoothed, now)
        return self._dynamic_step(landmarks, smoothed, now)

    def _output(
        self,
        mode: str,
        predicted_label: str = "",
        display_confidence: float = 0.0,
        confirmed_label: str = "",
        motion_score: float = 0.0,
    ) -> EngineOutput:
        self.current_mode = mode
        return EngineOutput(
            mode=mode,
            predicted_label=predicted_label,
            display_confidence=display_confidence,
            confirmed=bool(confirmed_label),
            confirmed_label=confirmed_label,
            text_buffer=self.text_buffer,
            motion_score=motion_score,
            dynamic_buffer_fill=len(self.dynamic_frame_buffer) / config.SEQ_LEN,
        )

    def _idle_step(self, now: float) -> EngineOutput:
        self.prev_landmarks = None
        self.motion_buffer.append(0.0)
        self._clear_dynamic_buffers()  # a hands-gone gap breaks sequence continuity

        if self.no_hands_since is None:
            self.no_hands_since = now
        elif (
            now - self.no_hands_since >= NO_HANDS_SPACE_S
            and self.text_buffer
            and not self.text_buffer.endswith(" ")
        ):
            self.text_buffer += " "

        return self._output("idle")

    def _static_step(
        self, landmarks: np.ndarray, smoothed: float, now: float
    ) -> EngineOutput:
        self._clear_dynamic_buffers()  # motion burst ended; don't stitch bursts

        features = extract_static_features(landmarks)
        proba = self._static_model.predict_proba(features[np.newaxis, :])[0]
        top = int(np.argmax(proba))
        self.static_pred_buffer.push(self._static_labels[top], float(proba[top]))

        dominant = self.static_pred_buffer.dominant_label
        rolling = self.static_pred_buffer.rolling_confidence

        confirmed_label = ""
        if (
            rolling >= self.confirm_frames / VOTE_WINDOW
            and self.static_pred_buffer.mean_confidence_of_dominant
            >= self.confirm_confidence
            and now - self.last_confirmed_time >= self.confirm_cooldown
        ):
            confirmed_label = dominant
            self.text_buffer += dominant
            self.last_confirmed_time = now

        return self._output(
            "static",
            predicted_label=dominant,
            display_confidence=rolling,
            confirmed_label=confirmed_label,
            motion_score=smoothed,
        )

    def _dynamic_step(
        self, landmarks: np.ndarray, smoothed: float, now: float
    ) -> EngineOutput:
        self.static_pred_buffer.reset()  # static votes are stale once moving

        self.dynamic_frame_buffer.append(landmarks)
        self.dynamic_motion_buffer.append(smoothed)

        confirmed_label = ""
        label, conf = self._last_dynamic_pred
        if len(self.dynamic_frame_buffer) == config.SEQ_LEN and all(
            m >= self.motion_threshold for m in self.dynamic_motion_buffer
        ):
            sequence = np.stack(self.dynamic_frame_buffer)
            features = extract_dynamic_features(sequence)
            proba = self._dynamic_model.predict_proba(features[np.newaxis])[0]
            top = int(np.argmax(proba))
            label, conf = self._dynamic_labels[top], float(proba[top])
            self._last_dynamic_pred = (label, conf)

            if (
                conf >= self.dynamic_confidence
                and now - self.last_confirmed_time >= self.confirm_cooldown
            ):
                confirmed_label = label
                self.text_buffer += label
                self.last_confirmed_time = now
                self._clear_dynamic_buffers()

        return self._output(
            "dynamic",
            predicted_label=label,
            display_confidence=conf,
            confirmed_label=confirmed_label,
            motion_score=smoothed,
        )
