"""Dataset distribution report.

Usage:
    python validator.py                 # static labels (default)
    python validator.py --mode dynamic
"""

import argparse

import pandas as pd

import config
import storage

# ANSI colors
GREEN, YELLOW, RED, CYAN, RESET, BOLD = (
    "\033[92m", "\033[93m", "\033[91m", "\033[96m", "\033[0m", "\033[1m",
)

BAR_WIDTH = 24


def status_for(total: int, target: int) -> tuple[str, str]:
    """Thresholds from the spec (1500/1000/500 static), scaled by target for dynamic."""
    scale = target / config.STATIC_TARGET
    if total == 0:
        return "MISSING", RED
    if total >= target:
        return "OK", GREEN
    if total >= round(1000 * scale):
        return "GOOD", CYAN
    if total < round(500 * scale):
        return "LOW", YELLOW
    return "...", RESET


def progress_bar(total: int, target: int) -> str:
    filled = min(BAR_WIDTH, round(BAR_WIDTH * total / target))
    return "█" * filled + "░" * (BAR_WIDTH - filled)


def label_counts(label: str, mode: str) -> tuple[int, dict[str, int]]:
    """Counts from the label CSV (ground truth)."""
    path = config.csv_path(label, mode)
    if not path.exists():
        return 0, {}
    contributor_col = pd.read_csv(path, usecols=["contributor_id"])["contributor_id"]
    return len(contributor_col), contributor_col.value_counts().to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="BISINDO dataset validator")
    parser.add_argument("--mode", choices=["static", "dynamic"], default="static")
    args = parser.parse_args()

    labels = sorted(config.STATIC_LABELS if args.mode == "static" else config.DYNAMIC_LABELS)
    target = config.target_for_mode(args.mode)
    manifest = storage.load_manifest()

    print(f"\n{BOLD}BISINDO dataset — {args.mode.upper()} (target {target}/class){RESET}\n")
    header = f"{'label':<6}{'total':>7}  {'progress':<{BAR_WIDTH + 2}}{'status':<9}contributors"
    print(header)
    print("-" * (len(header) + 20))

    grand_total = 0
    complete = 0
    mismatches = []
    for label in labels:
        total, per_contrib = label_counts(label, args.mode)
        grand_total += total
        if total >= target:
            complete += 1

        manifest_count = storage.manifest_total(manifest, label)
        if manifest_count != total:
            mismatches.append((label, total, manifest_count))

        status, color = status_for(total, target)
        contrib_str = ", ".join(f"{c}: {n}" for c, n in sorted(per_contrib.items())) or "-"
        print(
            f"{label:<6}{total:>7}  {progress_bar(total, target)}  "
            f"{color}{status:<9}{RESET}{contrib_str}"
        )

    readiness = 100 * grand_total / (target * len(labels))
    print("-" * (len(header) + 20))
    print(f"{BOLD}Total samples:{RESET}      {grand_total}")
    print(f"{BOLD}Classes complete:{RESET}   {complete} / {len(labels)}")
    print(f"{BOLD}Training readiness:{RESET} {readiness:.1f}% of {target * len(labels)} target samples\n")

    for label, csv_n, man_n in mismatches:
        print(f"{YELLOW}WARNING: {label} manifest count ({man_n}) != CSV rows ({csv_n}){RESET}")


if __name__ == "__main__":
    main()
