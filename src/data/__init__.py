from pathlib import Path


class DataNotFoundError(Exception):
    """Raised when no .npy samples exist under the expected data directory."""


def scan_label_dirs(data_dir: Path, labels: set[str]) -> dict[str, list[Path]]:
    """Map each label to its sorted .npy files; raise if nothing is found."""
    data_dir = Path(data_dir)
    found = {
        label: sorted((data_dir / label).glob("*.npy"))
        for label in sorted(labels)
        if (data_dir / label).is_dir()
    }
    found = {label: files for label, files in found.items() if files}
    if not found:
        raise DataNotFoundError(
            f"No .npy samples found under {data_dir}/. "
            "Collect data with collector.py, or generate test data with: "
            "python generate_dummy_data.py"
        )
    return found


__all__ = ["DataNotFoundError", "scan_label_dirs"]
