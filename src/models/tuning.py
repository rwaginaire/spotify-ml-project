import json
import time
from pathlib import Path

import joblib
import optuna
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

# XGBoost is the model being tuned, not RandomForest, even though RandomForest
# scored slightly higher in comparison.py (test 0.2321 vs 0.2205) — XGBoost
# trains ~3x faster, which was decided to matter more than the small accuracy gap.
TARGET_COL = "track_genre"
FEATURES_PATH = Path("data") / "features.csv"
BEST_PARAMS_PATH = Path("models") / "best_params.json"
MODEL_PATH = Path("models") / "tuned_model.pkl"

N_TRIALS = 30
CV_FOLDS = 5

# Fixed rather than searched — n_estimators was the single largest driver of
# per-trial training cost (up to 400 trees vs. as few as 50), so pinning it
# keeps every trial's cost comparable and the search itself fast.
FIXED_N_ESTIMATORS = 300

# 30 trials x 5-fold CV is 150 fits — run against the full ~91K-row training
# set that would take potentially over an hour. Tuning against a stratified
# subsample keeps each trial to seconds; the final model below is still
# fit on the full training set, so accuracy isn't sacrificed, only the search.
TUNING_SUBSAMPLE_SIZE = 15_000

optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_data(path: str | Path) -> tuple[pd.DataFrame, "pd.Series", LabelEncoder]:
    df = pd.read_csv(path)
    X = df.drop(columns=[TARGET_COL])
    le = LabelEncoder()
    y = le.fit_transform(df[TARGET_COL])
    return X, y, le


def _suggest_params(trial: optuna.Trial) -> dict:
    return {
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 5.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 10.0),
    }


def _make_objective(X_sub: pd.DataFrame, y_sub):
    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial)
        model = XGBClassifier(
            n_estimators=FIXED_N_ESTIMATORS,
            **params, random_state=42, verbosity=0, eval_metric="mlogloss"
        )
        scores = cross_val_score(model, X_sub, y_sub, cv=CV_FOLDS, scoring="accuracy")
        mean_score = scores.mean()
        print(f"[Trial {trial.number:>2}] CV={mean_score:.4f}  params={params}")
        return mean_score

    return objective


def evaluate(model: XGBClassifier, X_test: pd.DataFrame, y_test) -> None:
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    print(f"  Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precision: {precision_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    print(f"  F1:        {f1_score(y_test, y_pred, average='weighted', zero_division=0):.4f}")
    auc = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")
    print(f"  AUC-ROC:   {auc:.4f}")


def run(
    features_path: str | Path = FEATURES_PATH,
    best_params_path: str | Path = BEST_PARAMS_PATH,
    model_path: str | Path = MODEL_PATH,
) -> XGBClassifier:
    t0 = time.time()

    X, y, le = load_data(features_path)
    print(f"Loaded {len(X):,} rows x {X.shape[1]} features | {len(le.classes_)} classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Split  {len(X_train):,} train / {len(X_test):,} test")

    X_sub, _, y_sub, _ = train_test_split(
        X_train, y_train,
        train_size=TUNING_SUBSAMPLE_SIZE,
        random_state=42,
        stratify=y_train,
    )
    print(f"Tuning on a {len(X_sub):,}-row stratified subsample of the train set\n")

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(_make_objective(X_sub, y_sub), n_trials=N_TRIALS)

    best_params = {"n_estimators": FIXED_N_ESTIMATORS, **study.best_params}

    print(f"\nBest trial: #{study.best_trial.number}  CV={study.best_value:.4f}")
    print(f"Best params: {best_params}")

    best_params_path = Path(best_params_path)
    best_params_path.parent.mkdir(parents=True, exist_ok=True)
    with open(best_params_path, "w") as f:
        json.dump(best_params, f, indent=2)
    print(f"Saved best params to: {best_params_path}")

    print("\nTraining final model on full training set...")
    final_model = XGBClassifier(
        **best_params, random_state=42, verbosity=0, eval_metric="mlogloss"
    )
    final_model.fit(X_train, y_train)

    print("\nFinal test metrics:")
    evaluate(final_model, X_test, y_test)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_model, model_path)

    elapsed = time.time() - t0
    print(f"\nTuned model saved to: {model_path}")
    print(f"Elapsed: {elapsed/60:.1f} min")

    return final_model


if __name__ == "__main__":
    run()
