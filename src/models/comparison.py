import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

TARGET_COL = "track_genre"
FEATURES_PATH = Path("data") / "features.csv"
MODELS_DIR = Path("models")

# ---------------------------------------------------------------------------
# Candidates
# Three models chosen for this 114-class tabular audio problem:
#
# RandomForest  — tree ensemble that votes across 100 independent trees;
#                 robust to the moderate correlations still present between
#                 features (e.g. energy/acousticness), handles non-linear
#                 genre boundaries, and gives feature importances for free.
#
# XGBoost       — boosted trees that correct residual errors sequentially;
#                 typically the strongest out-of-the-box performer on tabular
#                 data and captures complex interactions between audio features
#                 (e.g. high energy + low acousticness → metal/EDM).
#
# LinearSVC     — large-margin linear classifier; kernel SVC (SVC) was ruled
#                 out for this size of problem since it trains one-vs-one
#                 (114 choose 2 = 6,441 pairwise classifiers) and scales
#                 quadratically-to-cubically with row count — infeasible at
#                 91K rows. LinearSVC uses the liblinear solver instead
#                 (one-vs-rest), trading the kernel trick for something that
#                 actually finishes.
#
# LightGBM was tried and dropped: even tuned, it scored below LinearSVC
# (test 0.0990 vs 0.1373) and below the LogisticRegression baseline (0.1548).
# ---------------------------------------------------------------------------

CANDIDATES: dict = {
    "RandomForest": RandomForestClassifier(random_state=42),
    "XGBoost": XGBClassifier(random_state=42, verbosity=0, eval_metric="mlogloss"),
    "LinearSVC": LinearSVC(random_state=42),
}


def load_data(path: str | Path) -> tuple[pd.DataFrame, np.ndarray, LabelEncoder]:
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET_COL])
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL])
    return X, y, le


def _print_separator(width: int = 68) -> None:
    print("=" * width)


def run(
    features_path: str | Path = FEATURES_PATH,
    models_dir: str | Path = MODELS_DIR,
) -> pd.DataFrame:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    X, y, le = load_data(features_path)
    print(f"Loaded {len(X):,} rows x {X.shape[1]} features | {len(le.classes_)} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split  {len(X_train):,} train / {len(X_test):,} test\n")

    rows = []

    for name, model in CANDIDATES.items():
        print(f"[{name}] 5-fold CV...", flush=True)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

        print(f"[{name}] Training on full train set...", flush=True)
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        test_acc = model.score(X_test, y_test)

        filename = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, models_dir / f"{filename}.pkl")

        rows.append({
            "Model": name,
            "CV Mean": round(cv_scores.mean(), 4),
            "CV Std":  round(cv_scores.std(),  4),
            "Test Acc": round(test_acc, 4),
            "Train Time": f"{train_time:.1f}s",
        })

        print(
            f"[{name}] CV={cv_scores.mean():.4f} ±{cv_scores.std():.4f} | "
            f"Test={test_acc:.4f} | Time={train_time:.1f}s\n"
        )

    table = pd.DataFrame(rows).set_index("Model")

    _print_separator()
    print(table.to_string())
    _print_separator()

    best = max(rows, key=lambda r: r["CV Mean"])
    runner_up = sorted(rows, key=lambda r: r["CV Mean"])[-2]
    print(
        f"\nBest:  {best['Model']}  "
        f"(CV {best['CV Mean']} ±{best['CV Std']}, Test {best['Test Acc']})"
    )
    print(
        f"       Outperforms baseline LogisticRegression (test acc 0.1548) "
        f"by {best['Test Acc'] - 0.1548:+.4f}."
    )

    return table


if __name__ == "__main__":
    run()
