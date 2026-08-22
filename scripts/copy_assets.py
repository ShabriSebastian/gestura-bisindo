"""Copy exported TFLite assets into the Android project.

Usage: python scripts/copy_assets.py
"""

import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TFLITE_DIR = PROJECT_ROOT / "models" / "tflite"
ASSETS_DIR = PROJECT_ROOT / "android" / "app" / "src" / "main" / "assets" / "gestura"


def main() -> int:
    files = sorted(TFLITE_DIR.glob("*")) if TFLITE_DIR.exists() else []
    files = [f for f in files if f.is_file()]
    if not files:
        print(
            f"ERROR: nothing to copy in {TFLITE_DIR}. Run: python export.py --model all",
            file=sys.stderr,
        )
        return 1

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Copying {len(files)} file(s) to {ASSETS_DIR}:")
    for src in files:
        shutil.copy2(src, ASSETS_DIR / src.name)
        size_kb = src.stat().st_size / 1024
        print(f"  {src.name:<32} {size_kb:>9.1f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
