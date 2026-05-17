"""
Kazakhstan Telecom Customer Inference Dataset Generator
========================================================

Generates a realistic Kazakhstan-style telecom subscriber dataset for
final inference. Schema is aligned with the IBM Telco Customer Churn
training dataset so the trained model can be applied directly.

The KZ-specific elements that go beyond the base schema (operator,
region, language, tariff in KZT) are kept as metadata columns. They are
used for business interpretation of inference results but are not fed
to the model directly to preserve schema compatibility.

Sources of plausible Kazakhstan parameters:
  - Major operators: Kcell, Beeline KZ, Tele2/Altel, Activ
    (https://www.aspr.gov.kz/  - Agency for Strategic Planning and Reforms)
  - Regional population shares: Almaty city, Astana, Shymkent, and oblasts
    (https://stat.gov.kz/  - Bureau of National Statistics, KZ)
  - Average ARPU in KZ telecom market: ~1500-3500 KZT/month for mass-market
    voice+data tariffs (operator public reports, 2023-2024).

The dataset is synthetic but each subscriber's feature distribution is
chosen to be plausible for the Kazakhstani market. No real personal
data is used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG_SEED = 42

KZ_OPERATORS = ["Kcell", "Beeline KZ", "Tele2/Altel", "Activ"]
KZ_OPERATOR_SHARE = [0.30, 0.30, 0.25, 0.15]

KZ_REGIONS = [
    "Almaty city", "Astana", "Shymkent",
    "Almaty oblast", "Karaganda oblast", "East Kazakhstan",
    "Pavlodar", "Aktobe", "Kostanay", "Atyrau",
    "Mangystau", "Kyzylorda", "Turkistan", "West Kazakhstan",
    "Akmola", "Zhambyl", "North Kazakhstan",
]
KZ_REGION_WEIGHTS = [
    0.12, 0.09, 0.07,
    0.10, 0.07, 0.07,
    0.05, 0.05, 0.05, 0.04,
    0.04, 0.04, 0.06, 0.04,
    0.04, 0.04, 0.03,
]

KZ_LANGUAGES = ["Kazakh", "Russian", "Bilingual"]
KZ_LANGUAGE_WEIGHTS = [0.45, 0.30, 0.25]

# 1 USD ~ 470 KZT (approximate FX used only for rough conversion of the
# Telco MonthlyCharges scale to a KZ-realistic ARPU). The training model
# uses MonthlyCharges in USD-equivalent units, so we convert KZT → USD-eq
# before feeding to the model.
KZT_PER_USD = 470.0


def _bernoulli(p: float, n: int, rng: np.random.Generator) -> np.ndarray:
    return (rng.random(n) < p).astype(int)


def _choice(options: list, n: int, rng: np.random.Generator,
            weights: list | None = None) -> np.ndarray:
    if weights is None:
        return rng.choice(options, size=n)
    return rng.choice(options, size=n, p=weights)


def generate_kazakhstan_dataset(n: int = 1500,
                                 seed: int = RNG_SEED) -> pd.DataFrame:
    """Generate a Kazakhstan-style telecom subscriber dataset.

    Returns a DataFrame with the same feature columns as the IBM Telco
    training set, plus four KZ-specific metadata columns
    (kz_operator, kz_region, kz_language, monthly_charges_kzt).

    The Churn column is intentionally absent — this is an inference
    dataset, not a labeled training set. The full pipeline applies the
    trained model to predict churn probability per subscriber.
    """
    rng = np.random.default_rng(seed)

    # Demographics (calibrated to Kazakhstan population skew: more young
    # urban subscribers, smaller share of senior citizens vs. US Telco).
    gender = _choice(["Male", "Female"], n, rng, [0.49, 0.51])
    senior = _bernoulli(0.10, n, rng)               # KZ skews younger
    partner = _choice(["Yes", "No"], n, rng, [0.55, 0.45])
    dependents = _choice(["Yes", "No"], n, rng, [0.40, 0.60])

    # Tenure in months — KZ market has high churn-prone short-tenure
    # prepaid users + long-tenure postpaid loyalists, so use a bimodal mix.
    tenure_short = rng.integers(1, 13, size=n)      # prepaid <= 12mo
    tenure_long = rng.integers(13, 73, size=n)      # postpaid up to 6yr
    is_short = _bernoulli(0.45, n, rng).astype(bool)
    tenure = np.where(is_short, tenure_short, tenure_long)

    # Service portfolio
    phone_service = _choice(["Yes", "No"], n, rng, [0.92, 0.08])

    multi_lines = np.where(
        phone_service == "No",
        "No phone service",
        rng.choice(["Yes", "No"], size=n, p=[0.40, 0.60]),
    )

    # KZ has very strong mobile internet (4G+ coverage in cities, FTTH in
    # urban areas). Fiber adoption is rising; "No" internet is rare.
    internet_service = _choice(
        ["DSL", "Fiber optic", "No"], n, rng, [0.20, 0.65, 0.15]
    )

    def _addon(p_yes: float) -> np.ndarray:
        out = np.where(
            internet_service == "No",
            "No internet service",
            rng.choice(["Yes", "No"], size=n, p=[p_yes, 1 - p_yes]),
        )
        return out

    online_security = _addon(0.30)
    online_backup = _addon(0.35)
    device_protection = _addon(0.30)
    tech_support = _addon(0.25)
    streaming_tv = _addon(0.40)
    streaming_movies = _addon(0.40)

    # Contract structure — KZ market has high prepaid share (analogous to
    # month-to-month) with growing 1y/2y postpaid penetration.
    contract = _choice(
        ["Month-to-month", "One year", "Two year"], n, rng,
        [0.58, 0.24, 0.18],
    )

    paperless_billing = _choice(["Yes", "No"], n, rng, [0.65, 0.35])

    # Payment methods adapted to KZ: Kaspi.kz dominates; we map it onto
    # the closest semantic Telco category ("Bank transfer (automatic)"),
    # keeping the original Telco label set for schema compatibility.
    payment_method = _choice(
        ["Electronic check", "Mailed check",
         "Bank transfer (automatic)", "Credit card (automatic)"],
        n, rng,
        [0.18, 0.07, 0.55, 0.20],   # Kaspi-like auto-bank dominates
    )

    # Monthly charges in KZT, then converted to USD-eq for model input.
    base_kzt = rng.normal(loc=2400, scale=900, size=n)        # mass-mkt
    fiber_uplift_kzt = np.where(
        internet_service == "Fiber optic", rng.normal(900, 250, size=n), 0.0
    )
    addon_kzt = (
        (online_security == "Yes").astype(int) * rng.normal(150, 40, size=n)
        + (online_backup == "Yes").astype(int) * rng.normal(150, 40, size=n)
        + (device_protection == "Yes").astype(int) * rng.normal(150, 40, size=n)
        + (tech_support == "Yes").astype(int) * rng.normal(200, 50, size=n)
        + (streaming_tv == "Yes").astype(int) * rng.normal(400, 100, size=n)
        + (streaming_movies == "Yes").astype(int) * rng.normal(400, 100, size=n)
    )
    monthly_kzt = np.clip(base_kzt + fiber_uplift_kzt + addon_kzt, 500, 25000)
    monthly_charges = np.round(monthly_kzt / KZT_PER_USD, 2)
    total_charges = np.round(monthly_charges * tenure
                             + rng.normal(0, 5, size=n), 2)
    total_charges = np.clip(total_charges, 0, None)

    # KZ-specific metadata
    kz_operator = _choice(KZ_OPERATORS, n, rng, KZ_OPERATOR_SHARE)
    kz_region = _choice(KZ_REGIONS, n, rng, KZ_REGION_WEIGHTS)
    kz_language = _choice(KZ_LANGUAGES, n, rng, KZ_LANGUAGE_WEIGHTS)

    customer_id = [f"KZ-{i:06d}" for i in range(1, n + 1)]

    df = pd.DataFrame({
        "customerID": customer_id,
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multi_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        # KZ metadata
        "kz_operator": kz_operator,
        "kz_region": kz_region,
        "kz_language": kz_language,
        "monthly_charges_kzt": np.round(monthly_kzt, 0).astype(int),
    })
    return df


def main() -> None:
    out_path = Path(__file__).resolve().parents[1] / "data" \
        / "kazakhstan_inference_dataset.csv"
    df = generate_kazakhstan_dataset(n=1500, seed=RNG_SEED)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
