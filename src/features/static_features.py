"""Static feature extraction: one (2, 21, 3) sample -> (162,) feature vector.

Layout (162 = 126 + 10 + 8 + 10 + 8):
    [  0:126]  raw flattened landmarks (hand R then L)
    [126:136]  fingertip->wrist distances   (5 per hand: R then L)
    [136:144]  adjacent fingertip distances (4 per hand: R then L)
    [144:154]  finger curl angles           (5 per hand: R then L)
    [154:162]  finger spread angles         (4 per hand: R then L)

A missing hand (all-zero slot) yields all-zero derived features.
"""

import numpy as np

# (MCP, fingertip) per finger: thumb, index, middle, ring, pinky
FINGERS = [(2, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
FINGERTIPS = [4, 8, 12, 16, 20]
ADJACENT_TIP_PAIRS = [(4, 8), (8, 12), (12, 16), (16, 20)]
BASE_MCPS = [2, 5, 9, 13, 17]

N_DERIVED_PER_HAND = 18  # 5 distances + 4 distances + 5 curls + 4 spreads
N_FEATURES = 126 + 2 * N_DERIVED_PER_HAND


def _angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """Angle in radians between two vectors; 0 if either is degenerate."""
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    return float(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)))


def _hand_derived(hand: np.ndarray) -> tuple[list, list, list, list]:
    """Derived features for one (21, 3) hand: (distances, adjacents, curls, spreads)."""
    if not hand.any():
        return [0.0] * 5, [0.0] * 4, [0.0] * 5, [0.0] * 4

    wrist = hand[0]
    tip_to_wrist = [float(np.linalg.norm(hand[t] - wrist)) for t in FINGERTIPS]
    adjacent = [float(np.linalg.norm(hand[a] - hand[b])) for a, b in ADJACENT_TIP_PAIRS]
    # Curl: angle at MCP between (wrist->MCP) and (MCP->tip).
    # ~0 when the finger is extended, grows as it curls.
    curls = [_angle(hand[mcp] - wrist, hand[tip] - hand[mcp]) for mcp, tip in FINGERS]
    # Spread: angle between adjacent finger base vectors (wrist->MCP).
    spreads = [
        _angle(hand[m1] - wrist, hand[m2] - wrist)
        for m1, m2 in zip(BASE_MCPS[:-1], BASE_MCPS[1:])
    ]
    return tip_to_wrist, adjacent, curls, spreads


def extract_static_features(sample: np.ndarray) -> np.ndarray:
    """Compute the (162,) feature vector for one normalized (2, 21, 3) sample."""
    sample = np.asarray(sample, dtype=np.float32)
    if sample.shape != (2, 21, 3):
        raise ValueError(f"expected sample shape (2, 21, 3), got {sample.shape}")

    dist_r, adj_r, curl_r, spread_r = _hand_derived(sample[0])
    dist_l, adj_l, curl_l, spread_l = _hand_derived(sample[1])

    return np.concatenate(
        [
            sample.ravel(),
            dist_r, dist_l,
            adj_r, adj_l,
            curl_r, curl_l,
            spread_r, spread_l,
        ]
    ).astype(np.float32)
