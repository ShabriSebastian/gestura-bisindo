"""Shared evaluation metrics for all models."""

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def compute_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]
) -> dict:
    """Return accuracy, per-class/macro/weighted F1, and confusion matrix.

    All values are JSON-serializable. `label_names[i]` is the name of class i.
    """
    class_indices = list(range(len(label_names)))
    per_class = f1_score(
        y_true, y_pred, labels=class_indices, average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "per_class_f1": {
            name: float(score) for name, score in zip(label_names, per_class)
        },
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=class_indices, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=class_indices, average="weighted", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_indices)
        .astype(int)
        .tolist(),
    }
