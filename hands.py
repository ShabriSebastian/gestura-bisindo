"""MediaPipe Hands wrapper: detection, normalization, and fixed R/L slot packing."""

from dataclasses import dataclass, field

import cv2
import mediapipe as mp
import numpy as np

import config

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


@dataclass
class FrameResult:
    """Detection result for a single frame.

    sample: (2, 21, 3) float32 — slot 0 = right/first hand, slot 1 = left/second.
            Normalized world landmarks; missing or invalid hands are all zeros.
    hand_count: number of valid (normalized) hands packed into `sample`.
    confidence: min handedness score across detected hands, 0.0 if none.
    image_landmarks: raw landmark protos for drawing only (never saved).
    """

    sample: np.ndarray
    hand_count: int = 0
    confidence: float = 0.0
    image_landmarks: list = field(default_factory=list)


def normalize_hand(world: np.ndarray) -> np.ndarray | None:
    """Translate to wrist origin, scale by wrist->middle-MCP distance.

    Returns None if the reference distance is degenerate (invalid detection).
    """
    translated = world - world[0]
    scale = float(np.linalg.norm(translated[9]))
    if scale < 1e-6:
        return None
    return (translated / scale).astype(np.float32)


class HandDetector:
    def __init__(self) -> None:
        self._hands = mp_hands.Hands(**config.MEDIAPIPE_CONFIG)

    def close(self) -> None:
        self._hands.close()

    def process(self, frame_bgr: np.ndarray) -> FrameResult:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._hands.process(rgb)

        sample = np.zeros(
            (config.NUM_HANDS, config.NUM_LANDMARKS, 3), dtype=np.float32
        )
        if not results.multi_hand_world_landmarks:
            return FrameResult(sample=sample)

        # Collect (handedness_label, score, normalized_landmarks) in detection order.
        detected = []
        scores = []
        for world_lms, handedness in zip(
            results.multi_hand_world_landmarks, results.multi_handedness
        ):
            cls = handedness.classification[0]
            scores.append(cls.score)
            world = np.array(
                [[lm.x, lm.y, lm.z] for lm in world_lms.landmark], dtype=np.float32
            )
            normalized = normalize_hand(world)
            if normalized is not None:
                detected.append((cls.label, normalized))

        # Slot 0 = "R" (right / first detected), slot 1 = "L" (left / second).
        # Assign by handedness; on conflict fall back to detection order.
        used = [False, False]
        for label, lms in detected:
            slot = 0 if label == "Right" else 1
            if used[slot]:
                slot = 1 - slot
            if used[slot]:
                continue
            sample[slot] = lms
            used[slot] = True

        return FrameResult(
            sample=sample,
            hand_count=sum(used),
            confidence=min(scores) if scores else 0.0,
            image_landmarks=list(results.multi_hand_landmarks or []),
        )

    @staticmethod
    def draw(frame_bgr: np.ndarray, result: FrameResult) -> None:
        for hand_lms in result.image_landmarks:
            mp_drawing.draw_landmarks(
                frame_bgr,
                hand_lms,
                mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style(),
            )
