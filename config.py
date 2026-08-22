"""Shared constants and path/schema helpers for the BISINDO collection pipeline."""

from pathlib import Path

# --- Label categories -------------------------------------------------------

STATIC_1H = {"C", "E", "I", "L", "O", "U", "V", "Z"}
STATIC_2H = {"A", "B", "D", "F", "G", "H", "K", "M", "N", "P", "Q", "S", "T", "W", "X"}
DYNAMIC_1H = {"J", "R"}
DYNAMIC_2H = {"Y"}

STATIC_LABELS = STATIC_1H | STATIC_2H
DYNAMIC_LABELS = DYNAMIC_1H | DYNAMIC_2H
ALL_LABELS = STATIC_LABELS | DYNAMIC_LABELS


def mode_for_label(label: str) -> str:
    return "static" if label in STATIC_LABELS else "dynamic"


def expected_hand_count(label: str) -> int:
    return 1 if label in (STATIC_1H | DYNAMIC_1H) else 2


# --- Collection targets ------------------------------------------------------

STATIC_TARGET = 1500
DYNAMIC_TARGET = 300
SEQ_LEN = 20

NUM_HANDS = 2
NUM_LANDMARKS = 21


def target_for_mode(mode: str) -> int:
    return STATIC_TARGET if mode == "static" else DYNAMIC_TARGET


# --- Capture behavior --------------------------------------------------------

CONF_THRESHOLD = 0.7
STATIC_COOLDOWN_S = 0.5
SEQUENCE_GAP_S = 1.0  # pause between saved dynamic sequences
COUNTDOWN_S = 3
CAPTURE_FLASH_S = 0.3

MEDIAPIPE_CONFIG = dict(
    static_image_mode=False,
    max_num_hands=NUM_HANDS,
    model_complexity=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# --- Paths -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
MANIFEST_PATH = PROJECT_ROOT / "manifest.json"


def label_dir(label: str, mode: str) -> Path:
    return DATA_DIR / mode / label


def csv_path(label: str, mode: str) -> Path:
    suffix = "landmarks" if mode == "static" else "sequences"
    return label_dir(label, mode) / f"{label}_{suffix}.csv"


def npy_filename(label: str, index: int) -> str:
    return f"{label}_{index:04d}.npy"


# --- CSV schemas -------------------------------------------------------------

def _hand_columns(prefix: str = "") -> list[str]:
    """126 landmark columns: lm_R_0_x ... lm_R_20_z, lm_L_0_x ... lm_L_20_z."""
    return [
        f"{prefix}lm_{hand}_{idx}_{axis}"
        for hand in ("R", "L")
        for idx in range(NUM_LANDMARKS)
        for axis in ("x", "y", "z")
    ]


def static_csv_columns() -> list[str]:
    return ["sample_id", "contributor_id", "timestamp", "hand_count"] + _hand_columns()


def dynamic_csv_columns() -> list[str]:
    cols = ["sequence_id", "contributor_id", "timestamp", "hand_count"]
    for frame in range(SEQ_LEN):
        cols += _hand_columns(prefix=f"f{frame}_")
    return cols


def csv_columns(mode: str) -> list[str]:
    return static_csv_columns() if mode == "static" else dynamic_csv_columns()
