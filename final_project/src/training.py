"""
Model training for Customer Churn Prediction.

Trains a baseline (Logistic Regression, Decision Tree) and advanced
models (Random Forest, XGBoost, LightGBM). Class imbalance is handled
via SMOTE inside an imblearn Pipeline.

CLI:
    python -m src.training
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier as _XGBClassifier

from .preprocessing import (
    build_feature_engineering,
    build_preprocessor,
    feature_columns,
    load_telco,
)

RANDOM_STATE = 42


class XGBClassifier(_XGBClassifier):
    """sklearn 1.8-compatible XGBClassifier.

    XGBoost 2.1.3 leaves `estimator_type=None` in the new
    `__sklearn_tags__()` interface introduced by scikit-learn 1.6+,
    so `is_classifier(...)` returns False and scoring fails. We patch
    the tag here so the model behaves as a proper classifier.
    """
    _estimator_type = "classifier"

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.estimator_type = "classifier"
        from sklearn.utils._tags import ClassifierTags
        tags.classifier_tags = ClassifierTags()
        return tags


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    df = build_feature_engineering(df)
    X = df[list(feature_columns())]
    y = df["Churn"].astype(int)
    return X, y


def make_pipeline(model) -> ImbPipeline:
    """Wrap (preprocessor → SMOTE → classifier) in an imblearn Pipeline.

    SMOTE is applied AFTER the preprocessor so that one-hot dummy
    columns are oversampled in the same numeric space the classifier
    sees, avoiding categorical-mode oversampling.
    """
    return ImbPipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("smote", SMOTE(random_state=RANDOM_STATE, k_neighbors=5)),
        ("clf", model),
    ])


def get_model_zoo() -> Dict[str, ImbPipeline]:
    """Return the dict of named model pipelines used in the comparison."""
    return {
        # Baselines
        "LogisticRegression": make_pipeline(
            LogisticRegression(
                max_iter=2000, solver="liblinear",
                C=1.0, random_state=RANDOM_STATE,
            )
        ),
        "DecisionTree": make_pipeline(
            DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=20, random_state=RANDOM_STATE,
            )
        ),
        # Advanced
        "RandomForest": make_pipeline(
            RandomForestClassifier(
                n_estimators=400, max_depth=None,
                min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE,
            )
        ),
        "XGBoost": make_pipeline(
            XGBClassifier(
                n_estimators=400, max_depth=6, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.9,
                eval_metric="logloss", n_jobs=-1,
                random_state=RANDOM_STATE,
            )
        ),
        "LightGBM": make_pipeline(
            LGBMClassifier(
                n_estimators=400, max_depth=-1, num_leaves=63,
                learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                n_jobs=-1, random_state=RANDOM_STATE, verbosity=-1,
            )
        ),
    }


def train_and_select_best(
    train_path: str | Path,
    out_dir: str | Path,
    test_size: float = 0.2,
) -> dict:
    """Fit all models, choose the best by ROC-AUC on the held-out test
    set, persist the best pipeline + the cross-validated comparison.

    Returns a summary dict with metrics and the name of the chosen model.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_telco(train_path)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    zoo = get_model_zoo()

    cv_table = []
    fitted: Dict[str, ImbPipeline] = {}
    for name, pipe in zoo.items():
        scores = cross_val_score(
            pipe, X_train, y_train,
            scoring="roc_auc", cv=cv, n_jobs=-1,
        )
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        cv_table.append({
            "model": name,
            "cv_roc_auc_mean": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()),
        })
        print(f"[CV] {name}: ROC-AUC = "
              f"{scores.mean():.4f} (+/- {scores.std():.4f})")

    cv_df = pd.DataFrame(cv_table).sort_values(
        "cv_roc_auc_mean", ascending=False,
    )
    best_name = cv_df.iloc[0]["model"]
    best_pipe = fitted[best_name]

    # Persist
    with open(out_dir / "best_model.pkl", "wb") as f:
        pickle.dump({"name": best_name, "pipeline": best_pipe}, f)
    cv_df.to_csv(out_dir / "cv_results.csv", index=False)

    # Persist the train/test indices for reproducibility
    np.savez(
        out_dir / "split.npz",
        train_idx=X_train.index.values,
        test_idx=X_test.index.values,
    )

    summary = {
        "best_model": best_name,
        "cv_results": cv_table,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "churn_rate_train": float(y_train.mean()),
        "churn_rate_test": float(y_test.mean()),
    }
    with open(out_dir / "training_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    train_and_select_best(
        train_path=here / "data" / "train_dataset.csv",
        out_dir=here / "models",
    )


if __name__ == "__main__":
    main()
