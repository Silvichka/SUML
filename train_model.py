from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
from mlflow.models.model import ModelInfo
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score, ConfusionMatrixDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


PROJECT_ROOT = Path(__file__).resolve().parent
APP_DIR = PROJECT_ROOT / "app"
MODEL_PATH = APP_DIR / "model.joblib"
METADATA_PATH = APP_DIR / "model_meta.json"

TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "iris-model-zoo"
REGISTERED_MODEL_NAME = "IrisModel"
PROJECT_VERSION = "v1.0.0"
RANDOM_STATE = 42

SKOPS_TRUSTED_TYPES = [
    "sklearn.metrics._dist_metrics.EuclideanDistance64",
    "sklearn.neighbors._kd_tree.KDTree",
    "sklearn.tree._tree.Tree",
]

def build_models() -> list[tuple[str, Any, dict[str, Any]]]:
    return [
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
            {"n_estimators": 100, "random_state": RANDOM_STATE},
        ),
        (
            "Logistic Regression",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(max_iter=1000)),
                ]
            ),
            {"C": 1.0, "max_iter": 1000, "scaling": True},
        ),
        (
            "SVM",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(C=1.0, kernel="rbf", probability=True)),
                ]
            ),
            {"C": 1.0, "kernel": "rbf", "probability": True, "scaling": True},
        ),
        (
            "KNN",
            Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
            {"n_neighbors": 5, "weights": "uniform", "scaling": True},
        ),
    ]


def calculate_metrics(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }

    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(X)
            metrics["roc_auc_ovr_macro"] = float(
                roc_auc_score(
                    y_true,
                    proba,
                    multi_class="ovr",
                    average="macro",
                )
            )
        except ValueError:
            pass

    return metrics


def log_run_artifacts(
    run_dir: Path,
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: np.ndarray,
) -> None:
    classification_report_path = run_dir / "classification_report.txt"
    classification_report_path.write_text(
        classification_report(y_true, y_pred, target_names=class_names, digits=4),
        encoding="utf-8",
    )

    cm = confusion_matrix(y_true, y_pred)

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    figure, axis = plt.subplots(figsize=(5, 4))
    disp.plot(ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion matrix",
    )
    figure.tight_layout()
    figure.savefig(run_dir / "confusion_matrix.png")

    joblib.dump(model, run_dir / "model.joblib")
    mlflow.log_artifacts(str(run_dir))


def main() -> None:
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    iris = load_iris()
    X_train, X_val, y_train, y_val = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=iris.target,
    )

    results: list[dict[str, Any]] = []
    for model_name, model, parameters in build_models():
        with mlflow.start_run(run_name=model_name) as run:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
            metrics = calculate_metrics(model, X_val, y_val, y_pred)

            mlflow.log_params(parameters)
            mlflow.log_metrics(metrics)
            mlflow.set_tags(
                {
                    "model_name": model_name,
                    "version": PROJECT_VERSION,
                    "evaluation_split": (
                        "stratified 80/20 split; random_state=42"
                    ),
                }
            )
            if "roc_auc_ovr_macro" not in metrics:
                mlflow.set_tag("roc_auc_status", "could not be calculated")

            with tempfile.TemporaryDirectory(prefix="iris-mlflow-") as temp_dir:
                log_run_artifacts(
                    Path(temp_dir), model, X_val, y_val, y_pred, iris.target_names
                )

            model_info: ModelInfo = mlflow.sklearn.log_model(
                sk_model=model,
                artifact_path="model",
                input_example=X_train[:5],
                skops_trusted_types=SKOPS_TRUSTED_TYPES,
            )
            results.append(
                {
                    "name": model_name,
                    "model": model,
                    "metrics": metrics,
                    "run_id": run.info.run_id,
                    "model_uri": model_info.model_uri,
                }
            )
            print(f"Logged {model_name}: F1-macro={metrics['f1_macro']:.4f}")

    winner = max(results, key=lambda result: result["metrics"]["f1_macro"])
    joblib.dump(winner["model"], MODEL_PATH)

    metadata = {
        "best_model": winner["name"],
        "metrics": winner["metrics"],
        "mlflow_run_id": winner["run_id"],
        "version": PROJECT_VERSION,
    }
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )

    registered_model = mlflow.register_model(
        model_uri=winner["model_uri"],
        name=REGISTERED_MODEL_NAME,
    )
    print(
        f"Best model: {winner['name']} "
        f"(F1-macro={winner['metrics']['f1_macro']:.4f})"
    )
    print(f"Registered {REGISTERED_MODEL_NAME} version {registered_model.version}")
    print(f"Saved winner and metadata to {APP_DIR}")


if __name__ == "__main__":
    main()
