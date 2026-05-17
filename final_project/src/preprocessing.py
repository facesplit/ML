"""
Preprocessing and feature engineering for the Telco / Kazakhstan churn data.

Public API:
    load_telco(path)              -> pd.DataFrame  (raw, but cleaned dtypes)
    load_kazakhstan(path)         -> pd.DataFrame
    build_feature_engineering(df) -> pd.DataFrame  (engineered features)
    build_preprocessor()          -> sklearn ColumnTransformer

The preprocessor and the feature engineering function are intentionally
schema-aligned for both the IBM Telco training set and the Kazakhstan
inference set, so the same fitted pipeline applies to both.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


CATEGORICAL_FEATURES = [
    "gender", "Partner", "Dependents",
    "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod",
]
NUMERICAL_FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    "AvgChargesPerMonth", "TenureGroup_num",
    "NumServices", "HasFiber", "AutoPayment",
]


def load_telco(path: str | Path) -> pd.DataFrame:
    """Load the IBM Telco CSV and fix the well-known TotalCharges issue."""
    df = pd.read_csv(path)
    # TotalCharges has 11 blank strings for tenure==0 — coerce and impute.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    # Normalize Churn -> 0/1
    if df["Churn"].dtype == object:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def load_kazakhstan(path: str | Path) -> pd.DataFrame:
    """Load the synthetic Kazakhstan inference dataset."""
    df = pd.read_csv(path)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    return df


def build_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features used by both training and inference.

    All features are derived row-wise from the raw columns and do not
    require any state fit on the training set, so the same function is
    safe to call on the Kazakhstan inference data.
    """
    out = df.copy()

    # Average monthly spend over observed tenure (handle tenure==0).
    safe_tenure = out["tenure"].replace(0, 1)
    out["AvgChargesPerMonth"] = out["TotalCharges"] / safe_tenure

    # Discrete tenure buckets (encoded as ordinal int for tree models).
    bins = [-1, 6, 12, 24, 48, 1000]
    out["TenureGroup_num"] = pd.cut(
        out["tenure"], bins=bins, labels=False
    ).astype(int)

    # Service-density feature: how many add-ons does the customer hold?
    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    out["NumServices"] = sum((out[c] == "Yes").astype(int) for c in addon_cols)

    out["HasFiber"] = (out["InternetService"] == "Fiber optic").astype(int)
    out["AutoPayment"] = out["PaymentMethod"].isin(
        ["Bank transfer (automatic)", "Credit card (automatic)"]
    ).astype(int)

    return out


def build_preprocessor() -> ColumnTransformer:
    """Build the column transformer used inside every model pipeline."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    # OHE — sklearn renamed sparse->sparse_output in 1.2; we use the new name.
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERICAL_FEATURES),
            ("cat", categorical_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def feature_columns() -> Iterable[str]:
    """All feature columns the model expects (post feature engineering)."""
    return list(NUMERICAL_FEATURES) + list(CATEGORICAL_FEATURES)
