"""MLflow Project: training dan manual logging model Telco Churn."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from mlflow.models import infer_signature
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "Telco_Churn_CI"
RANDOM_STATE = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_path",
        default="telco_churn_preprocessing",
        help="Folder berisi train.csv dan test.csv (relatif terhadap MLProject).",
    )
    return parser.parse_args()


def resolve_data_path(value: str) -> Path:
    supplied = Path(value).expanduser()
    candidates = [supplied, Path(__file__).resolve().parent / supplied]
    for candidate in candidates:
        if (candidate / "train.csv").is_file() and (candidate / "test.csv").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"train.csv/test.csv tidak ditemukan pada {value}")


def main() -> None:
    args = parse_args()
    data_dir = resolve_data_path(args.data_path)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    X_train, y_train = train.drop(columns="Churn"), train["Churn"]
    X_test, y_test = test.drop(columns="Churn"), test["Churn"]

    params = {
        "n_estimators": 200,
        "max_depth": 8,
        "min_samples_split": 10,
        "class_weight": "balanced",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    }
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
    }

    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)
    # `mlflow run` menyuntikkan ID run pembungkus. Lepaskan ID tersebut agar
    # training manual masuk ke experiment Telco_Churn_CI pada tracking server.
    os.environ.pop("MLFLOW_RUN_ID", None)
    with mlflow.start_run(run_name="random_forest_ci") as run:
        mlflow.log_params(params)
        mlflow.log_param("train_rows", len(train))
        mlflow.log_param("test_rows", len(test))
        mlflow.log_metrics(metrics)

        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_dir = Path(temp_dir)
            matrix = confusion_matrix(y_test, predictions)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set(title="Confusion Matrix - CI", xlabel="Predicted", ylabel="Actual")
            fig.tight_layout()
            fig.savefig(artifact_dir / "confusion_matrix.png", dpi=160)
            plt.close(fig)

            importance = pd.DataFrame(
                {"feature": X_test.columns, "importance": model.feature_importances_}
            ).sort_values("importance", ascending=False)
            importance.to_csv(artifact_dir / "feature_importance.csv", index=False)
            (artifact_dir / "metrics.json").write_text(
                json.dumps(metrics, indent=2), encoding="utf-8"
            )
            mlflow.log_artifacts(str(artifact_dir), artifact_path="evaluation")

        for filename in ["preprocessing_metadata.json", "preprocessor.joblib"]:
            artifact = data_dir / filename
            if artifact.is_file():
                mlflow.log_artifact(str(artifact), artifact_path="preprocessing")
        signature = infer_signature(X_train, model.predict(X_train))
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            signature=signature,
            input_example=X_train.head(3),
        )
        print(json.dumps({"run_id": run.info.run_id, "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
