"""
Kazakhstan-specific analysis of inference results.

Generates business-facing figures from results/predictions.csv:
  - risk band distribution
  - mean churn probability by operator / region / language
  - revenue at risk by operator (churn_proba * monthly_charges_kzt)

Usage:
    python -m src.run_kazakhstan_analysis
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    pred_path = here / "results" / "predictions.csv"
    fig_dir = here / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(pred_path)

    # 1) Risk band distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["Low", "Medium", "High", "Very high"]
    counts = df["risk_band"].value_counts().reindex(order).fillna(0)
    sns.barplot(
        x=counts.index, y=counts.values, ax=ax,
        palette=["#22c55e", "#eab308", "#f97316", "#ef4444"],
    )
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, f"{int(v)}", ha="center", fontsize=10)
    ax.set_title("Kazakhstan subscribers by predicted churn risk band")
    ax.set_xlabel("Risk band")
    ax.set_ylabel("Number of subscribers")
    fig.tight_layout()
    fig.savefig(fig_dir / "kz_risk_bands.png", dpi=140)
    plt.close(fig)

    # 2) Mean churn probability by operator
    fig, ax = plt.subplots(figsize=(6, 4))
    op = df.groupby("kz_operator")["churn_proba"].mean().sort_values()
    sns.barplot(x=op.values, y=op.index, ax=ax, color="#3a86ff")
    ax.set_title("Mean predicted churn probability by Kazakhstan operator")
    ax.set_xlabel("Mean churn probability")
    ax.set_xlim(0, 1)
    for i, (op_name, val) in enumerate(op.items()):
        ax.text(val + 0.01, i, f"{val:.3f}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "kz_churn_by_operator.png", dpi=140)
    plt.close(fig)

    # 3) Mean churn probability by region (top-12 by sample size)
    region_top = df["kz_region"].value_counts().head(12).index
    sub = df[df["kz_region"].isin(region_top)]
    reg = sub.groupby("kz_region")["churn_proba"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    sns.barplot(x=reg.values, y=reg.index, ax=ax, color="#7c3aed")
    ax.set_title("Mean predicted churn probability by region (top-12 KZ regions)")
    ax.set_xlabel("Mean churn probability")
    ax.set_xlim(0, 1)
    fig.tight_layout()
    fig.savefig(fig_dir / "kz_churn_by_region.png", dpi=140)
    plt.close(fig)

    # 4) By language preference
    lang = df.groupby("kz_language")["churn_proba"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    sns.barplot(x=lang.index, y=lang.values, ax=ax, color="#10b981")
    ax.set_title("Mean predicted churn probability by language")
    ax.set_ylim(0, 1)
    for i, v in enumerate(lang.values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", fontsize=10)
    ax.set_ylabel("Mean churn probability")
    fig.tight_layout()
    fig.savefig(fig_dir / "kz_churn_by_language.png", dpi=140)
    plt.close(fig)

    # 5) Revenue-at-risk by operator: KZT * churn_proba
    df["revenue_at_risk_kzt"] = df["monthly_charges_kzt"] * df["churn_proba"]
    rev = (
        df.groupby("kz_operator")["revenue_at_risk_kzt"].sum()
          .sort_values(ascending=True) / 1_000_000.0
    )
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sns.barplot(x=rev.values, y=rev.index, ax=ax, color="#ef4444")
    ax.set_title("Monthly revenue at risk by operator (synthetic KZ data)")
    ax.set_xlabel("Revenue at risk (mln KZT / month)")
    for i, v in enumerate(rev.values):
        ax.text(v + 0.05, i, f"{v:.2f}M", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "kz_revenue_at_risk.png", dpi=140)
    plt.close(fig)

    # 6) Histogram of predicted churn probabilities
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(df["churn_proba"], bins=30, kde=True, color="#3a86ff", ax=ax)
    ax.set_title("Distribution of predicted churn probabilities — Kazakhstan")
    ax.set_xlabel("Predicted churn probability")
    ax.set_ylabel("Number of subscribers")
    fig.tight_layout()
    fig.savefig(fig_dir / "kz_proba_histogram.png", dpi=140)
    plt.close(fig)

    # Persist a small summary table
    summary = pd.DataFrame({
        "metric": [
            "subscribers", "mean_churn_proba",
            "share_high_or_above", "total_revenue_at_risk_kzt",
        ],
        "value": [
            int(len(df)),
            float(df["churn_proba"].mean()),
            float((df["churn_proba"] >= 0.5).mean()),
            float(df["revenue_at_risk_kzt"].sum()),
        ],
    })
    summary.to_csv(here / "results" / "kz_inference_summary.csv", index=False)

    # Per-operator breakdown table
    op_table = df.groupby("kz_operator").agg(
        subscribers=("customerID", "count"),
        mean_proba=("churn_proba", "mean"),
        share_high=("churn_proba", lambda s: float((s >= 0.5).mean())),
        revenue_at_risk_kzt=("revenue_at_risk_kzt", "sum"),
    ).round(4)
    op_table.to_csv(here / "results" / "kz_operator_breakdown.csv")

    print("KZ analysis complete. Summary:")
    print(summary.to_string(index=False))
    print("\nOperator breakdown:")
    print(op_table.to_string())


if __name__ == "__main__":
    main()
