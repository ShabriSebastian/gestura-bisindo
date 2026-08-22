"""BISINDO model training.

Usage:
    python train.py --mode static --model rf
    python train.py --mode dynamic --model all
    python train.py --mode all --model all
"""

import argparse
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np

import config
from src.data import DataNotFoundError
from src.data.dynamic_loader import load_dynamic_dataset
from src.data.static_loader import load_static_dataset
from src.models import MODE_MODELS, MODEL_REGISTRY, model_filename

SEED = 42
MODELS_DIR = config.PROJECT_ROOT / "models"
RESULTS_DIR = config.PROJECT_ROOT / "results"


def set_seeds() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    import tensorflow as tf

    tf.random.set_seed(SEED)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BISINDO gesture classifiers")
    parser.add_argument("--mode", choices=["static", "dynamic", "all"], required=True)
    parser.add_argument(
        "--model", choices=[*MODEL_REGISTRY, "all"], default="all",
        help="Model name (must match --mode) or 'all'",
    )
    args = parser.parse_args()

    if args.model != "all" and args.mode != "all":
        if args.model not in MODE_MODELS[args.mode]:
            parser.error(
                f"--model {args.model} is a {('static' if args.model in MODE_MODELS['static'] else 'dynamic')} "
                f"model; valid for --mode {args.mode}: {', '.join(MODE_MODELS[args.mode])}"
            )
    return args


def run_mode(mode: str, model_names: list[str]) -> list[dict]:
    from sklearn.model_selection import train_test_split

    loader = load_static_dataset if mode == "static" else load_dynamic_dataset
    print(f"\n=== {mode.upper()} ===\nLoading dataset...")
    X, y, encoder = loader()
    label_names = list(encoder.classes_)
    print(f"  {len(X)} samples, {len(label_names)} classes, feature shape {X.shape[1:]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )

    encoder_path = MODELS_DIR / f"label_encoder_{mode}.pkl"
    joblib.dump(encoder, encoder_path)

    results = []
    for name in model_names:
        print(f"\nTraining {name.upper()}...")
        model = MODEL_REGISTRY[name](
            n_classes=len(label_names), input_shape=X.shape[1:]
        )
        start = time.perf_counter()
        model.train(X_train, y_train)
        elapsed = time.perf_counter() - start

        metrics = model.evaluate(X_test, y_test, label_names)
        model_path = MODELS_DIR / model_filename(name, mode)
        model.save(model_path)

        feature_count = int(np.prod(X.shape[1:])) if mode == "static" else X.shape[2]
        result = {
            "model": name,
            "mode": mode,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **metrics,
            "label_names": label_names,
            "n_train": len(X_train),
            "n_test": len(X_test),
            "feature_count": feature_count,
            "training_time_seconds": round(elapsed, 3),
        }
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        result_path = RESULTS_DIR / f"{mode}_{name}_{stamp}.json"
        with open(result_path, "w") as f:
            json.dump(result, f, indent=2)

        print(
            f"  accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f} "
            f"| {elapsed:.1f}s\n  saved {model_path.name}, {result_path.name}"
        )
        results.append(result)
    return results


def main() -> int:
    args = parse_args()
    set_seeds()
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    modes = ["static", "dynamic"] if args.mode == "all" else [args.mode]
    all_results = []
    for mode in modes:
        names = (
            MODE_MODELS[mode]
            if args.model == "all"
            else [args.model]
        )
        if args.model != "all" and args.model not in MODE_MODELS[mode]:
            continue  # --mode all with a specific model: run only its mode
        try:
            all_results.extend(run_mode(mode, names))
        except DataNotFoundError as e:
            print(
                f"\nERROR: {e}\nHint: python generate_dummy_data.py --mode {mode}",
                file=sys.stderr,
            )
            return 1

    if all_results:
        print("\n=== SUMMARY ===")
        for r in all_results:
            print(
                f"  {r['mode']:<8} {r['model']:<5} accuracy {r['accuracy']:.4f} "
                f"macro F1 {r['macro_f1']:.4f}"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
