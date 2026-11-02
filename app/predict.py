from pathlib import Path

import joblib
import numpy as np

model_path = Path(__file__).resolve().parent.parent / "model.joblib"

loaded_model = joblib.load(model_path)


def predict(features: list[float]) -> int:
    return int(loaded_model.predict(np.array([features]))[0])
