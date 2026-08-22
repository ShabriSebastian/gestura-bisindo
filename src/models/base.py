"""Shared Keras classifier wrapper: train / evaluate / save / load."""

import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow import keras

from src.utils.metrics import compute_metrics

SEED = 42
MAX_EPOCHS = 200
BATCH_SIZE = 32
PATIENCE = 15
VAL_SPLIT = 0.2


class KerasClassifier:
    """Base for all Keras models. Subclasses implement _build()."""

    name = "keras"

    def __init__(self, n_classes: int | None = None, input_shape: tuple | None = None,
                 model: keras.Model | None = None):
        if model is not None:
            self.model = model
            return
        self.model = self._build(input_shape, n_classes)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )

    def _build(self, input_shape: tuple, n_classes: int) -> keras.Model:
        raise NotImplementedError

    def train(self, X_train: np.ndarray, y_train: np.ndarray) -> "KerasClassifier":
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train, y_train, test_size=VAL_SPLIT, stratify=y_train, random_state=SEED
        )
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=PATIENCE, restore_best_weights=True
        )
        history = self.model.fit(
            X_tr, y_tr,
            validation_data=(X_val, y_val),
            epochs=MAX_EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stop],
            verbose=0,
        )
        epochs_run = len(history.history["loss"])
        best_val_acc = max(history.history["val_accuracy"])
        print(f"  [{self.name}] trained {epochs_run} epochs, best val accuracy {best_val_acc:.4f}")
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X, verbose=0)

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray,
                 label_names: list[str] | None = None) -> dict:
        if label_names is None:
            label_names = [str(i) for i in range(int(np.max(y_test)) + 1)]
        return compute_metrics(y_test, self.predict(X_test), label_names)

    def save(self, path) -> None:
        self.model.save(path)

    @classmethod
    def load(cls, path) -> "KerasClassifier":
        return cls(model=keras.models.load_model(path))
