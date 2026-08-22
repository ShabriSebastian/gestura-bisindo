"""Load the dynamic dataset: data/raw/dynamic/{LABEL}/*.npy -> features + labels."""

from pathlib import Path

import numpy as np
from sklearn.preprocessing import LabelEncoder

import config
from src.data import scan_label_dirs
from src.features import extract_dynamic_features


def load_dynamic_dataset(
    data_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """Return X (N, 20, 324), y (N,) integer labels, and the fitted LabelEncoder."""
    data_dir = Path(data_dir) if data_dir is not None else config.DATA_DIR / "dynamic"
    files_by_label = scan_label_dirs(data_dir, config.DYNAMIC_LABELS)

    features = []
    labels = []
    for label, files in files_by_label.items():
        for path in files:
            features.append(extract_dynamic_features(np.load(path)))
            labels.append(label)

    X = np.stack(features)
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    return X, y, encoder
