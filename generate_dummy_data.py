"""Generate class-conditioned dummy landmark data for pipeline testing.

Each label gets a fixed random base pattern (seeded from the label) plus
per-sample Gaussian noise, clipped to [-1, 1], so trained models can beat
chance and the full pipeline can be validated without real data.

Usage:
    python generate_dummy_data.py --mode all --samples 50
"""

import argparse
from datetime import datetime

import numpy as np

import config
import storage

NOISE_STD = 0.15


def generate_label_samples(label: str, mode: str, n: int) -> int:
    """Write n dummy .npy samples for one label; returns how many were written."""
    shape = (2, 21, 3) if mode == "static" else (config.SEQ_LEN, 2, 21, 3)
    base_rng = np.random.default_rng(42 + ord(label))
    base = base_rng.uniform(-0.7, 0.7, shape)
    noise_rng = np.random.default_rng(1042 + ord(label))

    directory = config.label_dir(label, mode)
    directory.mkdir(parents=True, exist_ok=True)
    start = storage.next_index(label, mode)

    for i in range(n):
        sample = np.clip(base + noise_rng.normal(0, NOISE_STD, shape), -1, 1)
        if config.expected_hand_count(label) == 1:
            sample[..., 1, :, :] = 0  # second hand slot empty for 1-hand gestures
        np.save(
            directory / config.npy_filename(label, start + i),
            sample.astype(np.float32),
        )
    return n


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dummy BISINDO data")
    parser.add_argument("--mode", choices=["static", "dynamic", "all"], default="all")
    parser.add_argument("--samples", type=int, default=50, help="Samples per class")
    parser.add_argument("--contributor", default="dummy")
    args = parser.parse_args()

    modes = ["static", "dynamic"] if args.mode == "all" else [args.mode]
    manifest = storage.load_manifest()
    now = datetime.now().isoformat(timespec="seconds")

    for mode in modes:
        labels = config.STATIC_LABELS if mode == "static" else config.DYNAMIC_LABELS
        for label in sorted(labels):
            n = generate_label_samples(label, mode, args.samples)
            entry = manifest.setdefault(
                label,
                {"total": 0, "target": config.target_for_mode(mode), "contributors": {}},
            )
            entry["total"] += n
            contrib = entry["contributors"].setdefault(args.contributor, {"count": 0})
            contrib["count"] += n
            contrib["last_updated"] = now
            print(f"  {mode}/{label}: +{n} samples")

    storage.save_manifest(manifest)
    print(f"Done. Manifest updated at {config.MANIFEST_PATH}")


if __name__ == "__main__":
    main()
