"""Generate feature-parity test vectors for the Android FeatureExtractor.

Writes landmark inputs + expected Python feature outputs to
android/app/src/test/resources/feature_test_vectors.json, consumed by
FeatureExtractorTest.kt (JVM unit test) to prove Kotlin == Python.

Usage: python scripts/generate_test_vectors.py
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.features import extract_dynamic_features, extract_static_features  # noqa: E402

OUT_PATH = (
    PROJECT_ROOT / "android" / "app" / "src" / "test" / "resources"
    / "feature_test_vectors.json"
)


def make_static_cases(rng) -> list[dict]:
    cases = []

    def add(name, sample):
        cases.append({
            "name": name,
            "hands": [sample[0].ravel().tolist(), sample[1].ravel().tolist()],
            "expected": extract_static_features(sample).tolist(),
        })

    for i in range(4):
        add(f"two_hands_{i}", rng.uniform(-1, 1, (2, 21, 3)).astype(np.float32))

    one_hand = rng.uniform(-1, 1, (2, 21, 3)).astype(np.float32)
    one_hand[1] = 0
    add("one_hand", one_hand)

    add("all_zeros", np.zeros((2, 21, 3), dtype=np.float32))

    tiny = (rng.uniform(-1, 1, (2, 21, 3)) * 1e-9).astype(np.float32)
    add("near_degenerate", tiny)

    coincident = rng.uniform(-1, 1, (2, 21, 3)).astype(np.float32)
    coincident[0, 4] = coincident[0, 8]  # identical fingertips -> zero distance
    add("coincident_tips", coincident)

    return cases


def make_dynamic_cases(rng) -> list[dict]:
    cases = []
    for i, name in enumerate(["sequence_two_hand", "sequence_one_hand"]):
        seq = rng.uniform(-1, 1, (20, 2, 21, 3)).astype(np.float32)
        if "one_hand" in name:
            seq[:, 1] = 0
        cases.append({
            "name": name,
            "frames": [[f[0].ravel().tolist(), f[1].ravel().tolist()] for f in seq],
            "expected": extract_dynamic_features(seq).tolist(),
        })
    return cases


def main() -> None:
    rng = np.random.default_rng(42)
    vectors = {
        "static_cases": make_static_cases(rng),
        "dynamic_cases": make_dynamic_cases(rng),
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(vectors))
    n = len(vectors["static_cases"]) + len(vectors["dynamic_cases"])
    print(f"Wrote {n} test cases ({OUT_PATH.stat().st_size // 1024} KB) to {OUT_PATH}")


if __name__ == "__main__":
    main()
