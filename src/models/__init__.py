from src.models.dynamic_model import GRUModel, LSTMModel, TCNModel
from src.models.static_model import MLPModel, RandomForestModel

MODEL_REGISTRY = {
    "rf": RandomForestModel,
    "mlp": MLPModel,
    "lstm": LSTMModel,
    "gru": GRUModel,
    "tcn": TCNModel,
}

MODE_MODELS = {
    "static": ["rf", "mlp"],
    "dynamic": ["lstm", "gru", "tcn"],
}


def model_filename(name: str, mode: str) -> str:
    ext = "pkl" if name == "rf" else "keras"
    return f"{name}_{mode}.{ext}"


__all__ = [
    "MODEL_REGISTRY",
    "MODE_MODELS",
    "model_filename",
    "RandomForestModel",
    "MLPModel",
    "LSTMModel",
    "GRUModel",
    "TCNModel",
]
