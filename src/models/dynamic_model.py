"""Dynamic gesture classifiers: LSTM, GRU, and from-scratch TCN (input: (20, 324))."""

from tensorflow import keras

from src.models.base import KerasClassifier


def _recurrent_stack(layer_cls, input_shape: tuple, n_classes: int, name: str) -> keras.Model:
    return keras.Sequential(
        [
            keras.layers.Input(shape=input_shape),
            layer_cls(64, return_sequences=True),
            keras.layers.Dropout(0.3),
            layer_cls(32),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(n_classes, activation="softmax"),
        ],
        name=name,
    )


class LSTMModel(KerasClassifier):
    name = "lstm"

    def _build(self, input_shape: tuple, n_classes: int) -> keras.Model:
        return _recurrent_stack(keras.layers.LSTM, input_shape, n_classes, "lstm_dynamic")


class GRUModel(KerasClassifier):
    name = "gru"

    def _build(self, input_shape: tuple, n_classes: int) -> keras.Model:
        return _recurrent_stack(keras.layers.GRU, input_shape, n_classes, "gru_dynamic")


def tcn_block(x, filters: int, dilation: int):
    """Dilated causal Conv1D block with residual connection."""
    y = keras.layers.Conv1D(
        filters,
        kernel_size=3,
        dilation_rate=dilation,
        padding="causal",
        activation="relu",
    )(x)
    y = keras.layers.BatchNormalization()(y)
    y = keras.layers.Dropout(0.2)(y)
    skip = x
    if x.shape[-1] != filters:
        skip = keras.layers.Conv1D(filters, kernel_size=1, padding="same")(x)
    return keras.layers.Add()([y, skip])


class TCNModel(KerasClassifier):
    name = "tcn"

    def _build(self, input_shape: tuple, n_classes: int) -> keras.Model:
        inputs = keras.layers.Input(shape=input_shape)
        x = inputs
        # Dilations 1, 2, 4 with kernel 3 -> receptive field 15 of 20 frames.
        for dilation in (1, 2, 4):
            x = tcn_block(x, filters=64, dilation=dilation)
        x = keras.layers.GlobalAveragePooling1D()(x)
        x = keras.layers.Dense(32, activation="relu")(x)
        outputs = keras.layers.Dense(n_classes, activation="softmax")(x)
        return keras.Model(inputs, outputs, name="tcn_dynamic")
