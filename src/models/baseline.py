import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET_COL = "track_genre"
FEATURES_PATH = Path("data") / "features.csv"
MODEL_PATH = Path("models") / "baseline.pkl"


def load_data(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]
    return X, y


def _print_separator() -> None:
    print(f"\n{'='*50}")


def evaluate(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    le: LabelEncoder,
) -> None:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    _print_separator()
    print("  Classification metrics")
    _print_separator()
    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"  F1:        {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    auc = roc_auc_score(
        le.transform(y_test), y_proba, multi_class="ovr", average="macro"
    )
    print(f"  AUC-ROC:   {auc:.4f}")



def run(
    features_path: str | Path = FEATURES_PATH,
    model_path: str | Path = MODEL_PATH,
) -> LogisticRegression:
    t0 = time.time()

    X, y = load_data(features_path)
    print(f"Loaded {len(X):,} rows x {X.shape[1]} features from {features_path}")

    le = LabelEncoder()
    le.fit(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split  {len(X_train):,} train / {len(X_test):,} test")

    print("\nTraining LogisticRegression...")
    model = LogisticRegression()
    model.fit(X_train, y_train)

    evaluate(model, X_test, y_test, le)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    elapsed = time.time() - t0
    print(f"\nModel saved to: {model_path}")
    print(f"Elapsed: {elapsed:.2f}s")

    return model


if __name__ == "__main__":
    run()
