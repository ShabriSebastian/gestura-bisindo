"""Dynamic feature extraction: one (20, 2, 21, 3) sequence -> (20, 324).

Per frame: the 162 static features, concatenated with their frame-to-frame
velocity (feat[t] - feat[t-1], frame 0 padded with zeros) -> 324 per frame.
"""

import numpy as np

from src.features.static_features import N_FEATURES, extract_static_features

SEQ_LEN = 20
N_FRAME_FEATURES = 2 * N_FEATURES


def extract_dynamic_features(sequence: np.ndarray) -> np.ndarray:
    """Compute the (20, 324) feature matrix for one (20, 2, 21, 3) sequence."""
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.shape != (SEQ_LEN, 2, 21, 3):
        raise ValueError(
            f"expected sequence shape ({SEQ_LEN}, 2, 21, 3), got {sequence.shape}"
        )

    frames = np.stack([extract_static_features(frame) for frame in sequence])
    velocity = np.zeros_like(frames)
    velocity[1:] = frames[1:] - frames[:-1]
    return np.concatenate([frames, velocity], axis=1)
