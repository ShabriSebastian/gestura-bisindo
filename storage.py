"""Persistence: .npy samples, per-label CSV appends, and manifest.json updates."""

import csv
import json
import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

import config

_NPY_INDEX_RE = re.compile(r"_(\d+)\.npy$")


# --- Manifest ----------------------------------------------------------------

def load_manifest() -> dict:
    if config.MANIFEST_PATH.exists():
        with open(config.MANIFEST_PATH) as f:
            return json.load(f)
    return {}


def save_manifest(manifest: dict) -> None:
    """Atomic write so a crash mid-capture never corrupts the manifest."""
    fd, tmp = tempfile.mkstemp(
        dir=config.MANIFEST_PATH.parent, prefix=".manifest_", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        os.replace(tmp, config.MANIFEST_PATH)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def record_capture(manifest: dict, label: str, mode: str, contributor: str) -> None:
    entry = manifest.setdefault(
        label, {"total": 0, "target": config.target_for_mode(mode), "contributors": {}}
    )
    entry["total"] += 1
    contrib = entry["contributors"].setdefault(contributor, {"count": 0})
    contrib["count"] += 1
    contrib["last_updated"] = datetime.now().isoformat(timespec="seconds")
    save_manifest(manifest)


def manifest_total(manifest: dict, label: str) -> int:
    return manifest.get(label, {}).get("total", 0)


# --- Resume ------------------------------------------------------------------

def next_index(label: str, mode: str) -> int:
    """Continue numbering from the highest existing .npy index in the label dir."""
    directory = config.label_dir(label, mode)
    if not directory.exists():
        return 1
    max_index = 0
    for path in directory.glob("*.npy"):
        m = _NPY_INDEX_RE.search(path.name)
        if m:
            max_index = max(max_index, int(m.group(1)))
    return max_index + 1


# --- Saving ------------------------------------------------------------------

def _append_csv_row(path: Path, columns: list[str], row: list) -> None:
    write_header = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(columns)
        writer.writerow(row)


def save_sample(
    label: str,
    mode: str,
    index: int,
    sample: np.ndarray,
    contributor: str,
    hand_count: int,
) -> str:
    """Save one static (2,21,3) sample or dynamic (20,2,21,3) sequence.

    Writes the .npy file, appends the flattened row to the label CSV, and
    returns the sample/sequence id.
    """
    directory = config.label_dir(label, mode)
    directory.mkdir(parents=True, exist_ok=True)

    filename = config.npy_filename(label, index)
    sample_id = filename[: -len(".npy")]
    np.save(directory / filename, sample.astype(np.float32))

    timestamp = datetime.now().isoformat(timespec="seconds")
    row = [sample_id, contributor, timestamp, hand_count] + [
        f"{v:.6f}" for v in sample.ravel()
    ]
    _append_csv_row(config.csv_path(label, mode), config.csv_columns(mode), row)
    return sample_id
