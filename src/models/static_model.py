"""Static gesture classifiers: Random Forest and MLP (input: 162 features)."""

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from tensorflow import keras

from src.models.base import SEED, KerasClassifier
from src.utils.metrics import compute_metrics


class RandomForestModel:
    name = "rf"

    def __init__(self, n_classes: int | None = None, input_shape: tuple | None = None,
                 model: RandomForestClassifier | None = None):
        self.clf = model or RandomForestClassifier(
            n_estimators=200, random_state=SEED, n_jobs=-1
        )

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "RandomForestModel":
        folds = min(5, int(np.bincount(y_train).min()))
        if folds >= 2:
            cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
            scores = cross_val_score(self.clf, X_train, y_train, cv=cv, n_jobs=-1)
            print(f"  [rf] {folds}-fold CV accuracy: {scores.mean():.4f} +/- {scores.std():.4f}")
        else:
            print("  [rf] too few samples per class for cross-validation, skipping")
        self.clf.fit(X_train, y_train)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(X)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 label_names: list[str] | None = None) -> dict:
        if label_names is None:
            label_names = [str(i) for i in range(int(np.max(y_test)) + 1)]
        return compute_metrics(y_test, self.predict(X_test), label_names)

    def save(self, path) -> None:
        joblib.dump(self.clf, path)

    @classmethod
    def load(cls, path) -> "RandomForestModel":
        return cls(model=joblib.load(path))


class MLPModel(KerasClassifier):
    name = "mlp"

    def _build(self, input_shape: tuple, n_classes: int) -> keras.Model:
        return keras.Sequential(
            [
                keras.layers.Input(shape=input_shape),
                keras.layers.Dense(256, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(0.3),
                keras.layers.Dense(128, activation="relu"),
                keras.layers.BatchNormalization(),
                keras.layers.Dropout(0.2),
                keras.layers.Dense(64, activation="relu"),
                keras.layers.Dense(n_classes, activation="softmax"),
            ],
            name="mlp_static",
        )
