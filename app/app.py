import json

import streamlit
from sklearn.datasets import load_iris

from common import METADATA_PATH
from predict import predict

iris = load_iris()

streamlit.title("Iris flower prediction.")
streamlit.write("Enter the flower measurements in centimeters")

sepal_length = streamlit.number_input("Sepal length", min_value=0.0, value=5.1, step=0.1)
sepal_width = streamlit.number_input("Sepal width", min_value=0.0, value=3.5, step=0.1)
petal_length = streamlit.number_input("Petal length", min_value=0.0, value=1.4, step=0.1)
petal_width = streamlit.number_input("Petal width", min_value=0.0, value=0.2, step=0.1)

if streamlit.button("Predict"):
    features = [sepal_length, sepal_width, petal_length, petal_width]
    prediction = predict(features)
    streamlit.success(f"Predicted species: {iris.target_names[prediction]}")

if METADATA_PATH.exists():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    metrics = metadata.get("metrics", {})

    streamlit.subheader("Model information")
    streamlit.write(f"Project version: {metadata.get('version', 'unknown')}")
    streamlit.write(f"Best model: {metadata.get('best_model', 'unknown')}")
    streamlit.write(f"MLflow run ID: {metadata.get('mlflow_run_id', 'unknown')}")
    if "accuracy" in metrics:
        streamlit.write(f"Accuracy: {metrics['accuracy']:.3f}")
    streamlit.markdown("[Show in MLflow UI](http://localhost:5000)")
