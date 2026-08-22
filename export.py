"""Export trained Keras models to TFLite for Android deployment.

Usage:
    python export.py --model mlp
    python export.py --model all
    python export.py --model all --validate

Always exports label encoders + feature_config.json alongside models.
RF is desktop-only and not exported (use MLP on Android).
"""

import argparse
import sys

EXPORTABLE = {
    "mlp": "static",
    "tcn": "dynamic",
    "lstm": "dynamic",
    "gru": "dynamic",
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Gestura models to TFLite")
    parser.add_argument("--model", choices=[*EXPORTABLE, "all"], default="all")
    parser.add_argument(
        "--validate", action="store_true",
        help="Compare TFLite vs Keras accuracy on the test split",
    )
    args = parser.parse_args()
    names = list(EXPORTABLE) if args.model == "all" else [args.model]

    from src.export.tflite_converter import (
        convert_model,
        export_feature_config,
        export_label_encoders,
    )

    print("Converting models...")
    try:
        for name in names:
            convert_model(name, EXPORTABLE[name])
        print("Exporting label encoders + feature config...")
        export_label_encoders()
        export_feature_config()
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1

    if args.validate:
        import joblib
        from sklearn.model_selection import train_test_split

        import config
        from src.data import DataNotFoundError
        from src.data.dynamic_loader import load_dynamic_dataset
        from src.data.static_loader import load_static_dataset
        from src.export.validator import validate_tflite

        print("Validating TFLite vs Keras accuracy...")
        loaders = {"static": load_static_dataset, "dynamic": load_dynamic_dataset}
        try:
            for mode, loader in loaders.items():
                mode_models = [n for n in names if EXPORTABLE[n] == mode]
                if not mode_models:
                    continue
                X, y, _ = loader()
                # Same split as train.py so we validate on true held-out data
                _, X_test, _, y_test = train_test_split(
                    X, y, test_size=0.2, stratify=y, random_state=42
                )
                encoder = joblib.load(
                    config.PROJECT_ROOT / "models" / f"label_encoder_{mode}.pkl"
                )
                for name in mode_models:
                    validate_tflite(name, mode, X_test, y_test, encoder)
        except DataNotFoundError as e:
            print(
                f"ERROR: validation needs data: {e}\n"
                "Hint: python generate_dummy_data.py --mode all",
                file=sys.stderr,
            )
            return 1

    print("Done. Output in models/tflite/ — next: python scripts/copy_assets.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
