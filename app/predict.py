import joblib
import numpy as np
from common import MODEL_PATH

loaded_model = joblib.load(MODEL_PATH)


def predict(features: list[float]) -> int:
    return int(loaded_model.predict(np.array([features]))[0])
