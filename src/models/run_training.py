import json
import sys
import time
from pathlib import Path

import joblib
import mlflow

# Windows' default console encoding (cp1252) can't print the emoji MLflow
# writes to stdout after each run ends, which would otherwise crash the script.
sys.stdout.reconfigure(encoding="utf-8")
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

TARGET_COL = "track_genre"
FEATURES_PATH = Path("data") / "features.csv"
BEST_PARAMS_PATH = Path("models") / "best_params.json"
PRODUCTION_MODEL_PATH = Path("models") / "production_model.pkl"

# Reuse the same paths baseline.py / tuning.py already save to, rather than
# duplicating each model under a new name.
ARTIFACT_PATHS = {
    "baseline": Path("models") / "baseline.pkl",
    "tuned_best": Path("models") / "tuned_model.pkl",
}

MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
EXPERIMENT_NAME = "spotify-genre-classifier"


def load_data(path: str | Path) -> tuple[pd.DataFrame, "pd.Series", LabelEncoder]:
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET_COL])
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL])
    return X, y, le


def _model_configs(best_params_path: str | Path) -> dict:
    with open(best_params_path) as f:
        tuned_params = json.load(f)

    return {
        "baseline": (LogisticRegression, {}),
        "tuned_best": (
            XGBClassifier,
            {**tuned_params, "random_state": 42, "verbosity": 0, "eval_metric": "mlogloss"},
        ),
    }


def _log_split_metrics(model, X, y, split: str) -> None:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)
    accuracy = accuracy_score(y, y_pred)
    auc = roc_auc_score(y, y_proba, multi_class="ovr", average="macro")
    mlflow.log_metric(f"{split}_accuracy", accuracy)
    mlflow.log_metric(f"{split}_auc", auc)
    print(f"  {split:<5} accuracy={accuracy:.4f}  auc={auc:.4f}")


def run(
    features_path: str | Path = FEATURES_PATH,
    best_params_path: str | Path = BEST_PARAMS_PATH,
    production_model_path: str | Path = PRODUCTION_MODEL_PATH,
) -> None:
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    X, y, le = load_data(features_path)
    print(f"Loaded {len(X):,} rows x {X.shape[1]} features | {len(le.classes_)} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split  {len(X_train):,} train / {len(X_test):,} test\n")

    configs = _model_configs(best_params_path)
    tuned_model = None

    for model_name, (model_class, params) in configs.items():
        print(f"[{model_name}]")
        t0 = time.time()

        with mlflow.start_run(run_name=model_name):
            mlflow.log_param("model_name", model_name)
            mlflow.log_params(params)

            model = model_class(**params)
            model.fit(X_train, y_train)

            _log_split_metrics(model, X_train, y_train, "train")
            _log_split_metrics(model, X_test, y_test, "test")

            artifact_path = ARTIFACT_PATHS[model_name]
            artifact_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, artifact_path)
            mlflow.log_artifact(str(artifact_path))

        print(f"  Time: {time.time() - t0:.1f}s\n")

        if model_name == "tuned_best":
            tuned_model = model

    production_model_path = Path(production_model_path)
    production_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(tuned_model, production_model_path)
    print(f"Production model saved to: {production_model_path}")


if __name__ == "__main__":
    run()
