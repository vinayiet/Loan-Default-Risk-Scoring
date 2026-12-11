from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data import FEATURES, TARGET

PROCESSED_DIR = Path("data/processed")


def evaluate(name: str, model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Compute ROC-AUC, PR-AUC, and Recall on a given split."""
    probs = model.predict_proba(X)[:, 1]
    preds = model.predict(X)
    metrics = {
        "roc_auc": roc_auc_score(y, probs),
        "pr_auc": average_precision_score(y, probs),
        "recall": recall_score(y, preds),
    }
    print(
        f"{name:<20} | ROC-AUC: {metrics['roc_auc']:.4f} "
        f"| PR-AUC: {metrics['pr_auc']:.4f} | Recall: {metrics['recall']:.4f}"
    )
    return metrics


def main() -> None:
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    X_train, y_train = train[FEATURES], train[TARGET]
    X_test, y_test = test[FEATURES], test[TARGET]

    dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)

    lr = Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=1000, class_weight="balanced"),
            ),
        ]
    ).fit(X_train, y_train)
    print("Baseline Model Trained successfully!")
    evaluate("Dummy (prior)", dummy, X_test, y_test)
    evaluate("LogisticRegression", lr, X_test, y_test)


if __name__ == "__main__":
    main()
