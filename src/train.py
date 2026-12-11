import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from data import FEATURES, TARGET
from evaluate import age_slice_report, log_evaluation_plots, log_permutation_importance

PROCESSED_DIR = Path("data/processed")

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("Model Tracking Experiment")

train = pd.read_csv(PROCESSED_DIR / "train.csv")
test = pd.read_csv(PROCESSED_DIR / "test.csv")

Xtr, ytr = train[FEATURES], train[TARGET]
Xte, yte = test[FEATURES], test[TARGET]

# scale_pos_weight for class imbalance
SPW = float((ytr == 0).sum() / (ytr == 1).sum())
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

THRESHOLD = 0.5  # replace with the cost-based threshold you chose in Step 3


def make_pipeline(clf, scale: bool = False) -> Pipeline:
    """Create a preprocessing and classification pipeline."""
    # simple imputer -> scale (True) -> clf
    # True -> Simple Imputer -> Scaler -> Model 
    # False -> Simple Imputer -> MOdel 
    steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("clf", clf))
    return Pipeline(steps)


def evaluate(pipe: Pipeline) -> dict[str, float]:
    """Evaluate pipeline on the holdout test split."""
    probs = pipe.predict_proba(Xte)[:, 1]
    return {
        "test_roc_auc": roc_auc_score(yte, probs),
        "test_pr_auc": average_precision_score(yte, probs),
    }


def run_model(name: str, pipe: Pipeline, params: dict) -> None:
    """Run cross-validation, fit on full training set, and log to MLflow."""
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        cv_auc = cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=-1)
        mlflow.log_metric("cv_roc_auc_mean", float(cv_auc.mean()))
        mlflow.log_metric("cv_roc_auc_std", float(cv_auc.std()))

        pipe.fit(Xtr, ytr)
        mlflow.log_metrics(evaluate(pipe))
        print(f"{name:<15} | CV AUC: {cv_auc.mean():.4f}")


def compare_baselines() -> None:
    """Evaluate and log baseline models."""
    # 1. Model -> Logistic Regression 
    run_model(
        "logreg",
        make_pipeline(
            LogisticRegression(max_iter=1500, class_weight="balanced"),
            scale=True,
        ),
        {"model": "logreg", "class_weight": "balanced"},
    )

    # 2. Random Forest
    run_model(
        "random_forest",
        make_pipeline(
            RandomForestClassifier(
                n_estimators=250,
                max_depth=8,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            )
        ),
        {"model": "rf", "n_estimators": 250, "max_depth": 8},
    )
    # 3. XGboost Classifier 
    run_model(
        "xgb_default",
        make_pipeline(
            XGBClassifier(
                n_estimators=350,
                scale_pos_weight=SPW,
                eval_metric="auc",
                random_state=42,
            )
        ),
        {"model": "xgb", "n_estimators": 350},
    )


def tune_xgb(n_trials: int = 15) -> None:
    """Tune XGBoost hyperparameters with Optuna and log best model to MLflow."""
    with mlflow.start_run(run_name="xgb_optuna"):

        def objective(trial: optuna.Trial) -> float:
            params = {
                
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 2, 7),
                "learning_rate": trial.suggest_float(
                    "learning_rate", 0.01, 0.3, log=True
                ),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            }

            with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
                mlflow.log_params(params)
                pipe = make_pipeline(
                    XGBClassifier(
                        **params,
                        scale_pos_weight=SPW,
                        eval_metric="auc",
                        random_state=42,
                        n_jobs=-1,
                    )
                )
                auc = float(
                    cross_val_score(
                        pipe, Xtr, ytr, cv=cv, scoring="roc_auc", n_jobs=1
                    ).mean()
                )
                mlflow.log_metric("cv_roc_auc_mean", auc)
                return auc

        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        
        study.optimize(objective, n_trials=n_trials)

        best = study.best_params
        mlflow.log_params({f"best_{k}": v for k, v in best.items()})
        mlflow.log_metric("best_cv_roc_auc", float(study.best_value))

        final = make_pipeline(
            XGBClassifier(
                **best,
                scale_pos_weight=SPW,
                eval_metric="auc",
                random_state=42,
                n_jobs=-1,
            )
        )
        final.fit(Xtr, ytr)
        metrics = evaluate(final)
        mlflow.log_metrics(metrics)

        # Evaluation artifacts: curves, age-slice report, permutation importance
        log_evaluation_plots(final, Xte, yte, THRESHOLD)
        age_slice_report(final, test, FEATURES, TARGET, THRESHOLD).to_csv(
            "age_slices.csv", index=False
        )
        mlflow.log_artifact("age_slices.csv")
        log_permutation_importance(final, Xte, yte)

      
        SKOPS_TRUSTED_TYPES = [
            "numpy.dtype",
            "xgboost.core.Booster",
            "xgboost.sklearn.XGBClassifier",
        ]

        mlflow.sklearn.log_model(
            final,
            name="model",
            registered_model_name="loan-default-model",
            input_example=Xtr.head(3),
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )
        print("Best CV AUC:", round(study.best_value, 4), metrics)


if __name__ == "__main__":
    compare_baselines()
    tune_xgb()