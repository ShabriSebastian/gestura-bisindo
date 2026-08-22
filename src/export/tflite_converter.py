"""Keras -> TFLite conversion plus label-encoder / feature-config export.

No cv2/mediapipe imports here — pure model + JSON tooling.
"""

import inspect
import json
import sys
import tempfile
from pathlib import Path

import joblib
import tensorflow as tf

import config
from src.features import N_FEATURES, N_FRAME_FEATURES
from src.inference.engine import VOTE_WINDOW, GesturaEngine
from src.models import MODE_MODELS, MODEL_REGISTRY, model_filename

MODELS_DIR = config.PROJECT_ROOT / "models"
TFLITE_DIR = MODELS_DIR / "tflite"

# Recurrent layers don't fully fuse to TFLite builtins under Keras 3;
# they need the flex (SELECT_TF_OPS) delegate on-device.
FLEX_MODELS = {"lstm", "gru"}


def _converter_for(model: tf.keras.Model) -> tf.lite.TFLiteConverter:
    # Always convert via SavedModel: under Keras 3 / TF 2.16,
    # from_keras_model aborts the process (uncatchable LLVM error) on
    # BatchNormalization layers; from_saved_model is the reliable path.
    saved_dir = Path(tempfile.mkdtemp(prefix="gestura_export_"))
    model.export(str(saved_dir))
    return tf.lite.TFLiteConverter.from_saved_model(str(saved_dir))


def _uses_flex_ops(tflite_bytes: bytes) -> bool:
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    return any(d["op_name"].startswith("Flex") for d in interpreter._get_ops_details())


def convert_model(model_name: str, mode: str) -> Path:
    """Convert a trained Keras model to dynamic-range-quantized TFLite."""
    keras_path = MODELS_DIR / model_filename(model_name, mode)
    if not keras_path.exists():
        raise FileNotFoundError(
            f"{keras_path} not found. Run python train.py --mode {mode} "
            f"--model {model_name} first"
        )

    wrapper = MODEL_REGISTRY[model_name].load(keras_path)
    converter = _converter_for(wrapper.model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if model_name in FLEX_MODELS:
        converter.target_spec.supported_ops = [
            tf.lite.OpsSet.TFLITE_BUILTINS,
            tf.lite.OpsSet.SELECT_TF_OPS,
        ]
    tflite_bytes = converter.convert()

    TFLITE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = TFLITE_DIR / f"{model_name}_{mode}.tflite"
    out_path.write_bytes(tflite_bytes)

    flex = _uses_flex_ops(tflite_bytes)
    size_kb = out_path.stat().st_size // 1024
    print(
        f"  {out_path.name}: {size_kb} KB, "
        f"ops: {'flex (SELECT_TF_OPS) required' if flex else 'builtins only'}"
    )
    return out_path


def export_label_encoders() -> None:
    TFLITE_DIR.mkdir(parents=True, exist_ok=True)
    for mode in ("static", "dynamic"):
        encoder_path = MODELS_DIR / f"label_encoder_{mode}.pkl"
        if not encoder_path.exists():
            raise FileNotFoundError(
                f"{encoder_path} not found. Run python train.py --mode {mode} first"
            )
        encoder = joblib.load(encoder_path)
        out = TFLITE_DIR / f"label_encoder_{mode}.json"
        out.write_text(json.dumps({"classes": list(encoder.classes_)}, indent=2))
        print(f"  {out.name}: {len(encoder.classes_)} classes")


def export_feature_config() -> None:
    """Write feature_config.json — the single source of truth for Android."""
    defaults = {
        name: param.default
        for name, param in inspect.signature(GesturaEngine.__init__).parameters.items()
        if param.default is not inspect.Parameter.empty
    }
    feature_config = {
        "static_feature_dim": N_FEATURES,
        "dynamic_feature_dim": N_FRAME_FEATURES,
        "seq_len": config.SEQ_LEN,
        "static_labels": sorted(config.STATIC_LABELS),
        "dynamic_labels": sorted(config.DYNAMIC_LABELS),
        "motion_threshold": defaults["motion_threshold"],
        "confirm_frames": defaults["confirm_frames"],
        "confirm_window": VOTE_WINDOW,
        "confirm_confidence": defaults["confirm_confidence"],
        "dynamic_confidence": defaults["dynamic_confidence"],
        "confirm_cooldown_ms": int(defaults["confirm_cooldown"] * 1000),
        "default_static_model": "mlp",
        "default_dynamic_model": "tcn",
    }
    TFLITE_DIR.mkdir(parents=True, exist_ok=True)
    out = TFLITE_DIR / "feature_config.json"
    out.write_text(json.dumps(feature_config, indent=2))
    print(f"  {out.name} written")
