"""
Apply the trained churn model to the Kazakhstan inference dataset.

Usage:
    python -m src.inference
"""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from .preprocessing import (
    build_feature_engineering, feature_columns, load_kazakhstan,
)


def run_kazakhstan_inference(
    model_path: str | Path,
    kz_path: str | Path,
    out_path: str | Path,
) -> pd.DataFrame:
    """Load the persisted best pipeline and predict churn probability
    for every Kazakhstan subscriber. Writes results to predictions.csv.
    """
    with open(model_path, "rb") as f:
        bundle = pickle.load(f)
    pipeline = bundle["pipeline"]
    model_name = bundle["name"]

    df = load_kazakhstan(kz_path)
    feat = build_feature_engineering(df)
    X = feat[list(feature_columns())]

    proba = pipeline.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)

    out = df.copy()
    out["churn_proba"] = proba.round(4)
    out["churn_pred"] = pred
    out["risk_band"] = pd.cut(
        out["churn_proba"],
        bins=[-0.01, 0.20, 0.50, 0.80, 1.01],
        labels=["Low", "Medium", "High", "Very high"],
    )
    out["model_used"] = model_name

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    return out


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    df = run_kazakhstan_inference(
        model_path=here / "models" / "best_model.pkl",
        kz_path=here / "data" / "kazakhstan_inference_dataset.csv",
        out_path=here / "results" / "predictions.csv",
    )
    print(f"Predicted {len(df)} Kazakhstan subscribers.")
    print(df["risk_band"].value_counts())
    print("Mean churn probability per operator:")
    print(df.groupby("kz_operator")["churn_proba"].mean().round(4))


if __name__ == "__main__":
    main()
