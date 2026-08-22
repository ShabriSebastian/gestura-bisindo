"""TFLite vs Keras accuracy comparison."""

import numpy as np
import tensorflow as tf

import config
from src.models import MODEL_REGISTRY, model_filename

MODELS_DIR = config.PROJECT_ROOT / "models"
TFLITE_DIR = MODELS_DIR / "tflite"
MAX_ACCURACY_DELTA = 0.02


def _tflite_predict_all(tflite_path, X: np.ndarray) -> np.ndarray:
    """Per-sample inference (TFLite interpreter is single-batch)."""
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    preds = np.empty(len(X), dtype=np.int64)
    for i, sample in enumerate(X):
        interpreter.set_tensor(inp["index"], sample[np.newaxis].astype(np.float32))
        interpreter.invoke()
        preds[i] = int(np.argmax(interpreter.get_tensor(out["index"])[0]))
    return preds


def validate_tflite(model_name, mode, X_test, y_test, label_encoder) -> dict:
    """Compare TFLite accuracy against the original Keras model on X_test."""
    keras_model = MODEL_REGISTRY[model_name].load(
        MODELS_DIR / model_filename(model_name, mode)
    )
    keras_acc = float(np.mean(keras_model.predict(X_test) == y_test))

    tflite_path = TFLITE_DIR / f"{model_name}_{mode}.tflite"
    tflite_preds = _tflite_predict_all(tflite_path, X_test)
    tflite_acc = float(np.mean(tflite_preds == y_test))

    delta = abs(keras_acc - tflite_acc)
    result = {
        "keras_accuracy": keras_acc,
        "tflite_accuracy": tflite_acc,
        "accuracy_delta": delta,
        "n_samples": len(X_test),
    }
    status = "OK" if delta < MAX_ACCURACY_DELTA else "WARNING: delta exceeds 2%!"
    print(
        f"  {model_name}_{mode}: keras {keras_acc:.4f} vs tflite {tflite_acc:.4f} "
        f"(delta {delta:.4f}, n={len(X_test)}) {status}"
    )
    return result
