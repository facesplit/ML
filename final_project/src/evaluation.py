"""
Model evaluation utilities and figure generation.

Public API:
    evaluate_model(pipeline, X_test, y_test) -> dict of metrics
    plot_confusion_matrix(...)
    plot_roc_pr(...)
    plot_feature_importance(...)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score, classification_report, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve,
)

sns.set_theme(style="whitegrid", context="notebook")


def evaluate_model(pipeline, X_test, y_test, threshold: float = 0.5) -> Dict:
    """Compute the full metric battery required by the project spec."""
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
        "f1": float(f1_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred)),
        "threshold": float(threshold),
        "classification_report": classification_report(
            y_test, pred, output_dict=True, zero_division=0,
        ),
    }
    return metrics


def plot_confusion_matrix(
    y_true, y_pred, out_path: str | Path, title: str = "Confusion matrix",
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False,
        xticklabels=["No churn", "Churn"],
        yticklabels=["No churn", "Churn"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_roc_pr(
    pipelines: Dict[str, object], X_test, y_test, out_dir: str | Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, pipe in pipelines.items():
        proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        prec, rec, _ = precision_recall_curve(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)
        pr_auc = average_precision_score(y_test, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc:.3f})")
        axes[1].plot(rec, prec, label=f"{name} (AP={pr_auc:.3f})")

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey")
    axes[0].set(xlabel="FPR", ylabel="TPR", title="ROC curves")
    axes[0].legend(loc="lower right", fontsize=8)
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title="Precision-Recall curves")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "roc_pr_curves.png", dpi=140)
    plt.close(fig)


def plot_metric_comparison(
    rows: Iterable[Dict], out_path: str | Path,
) -> None:
    df = pd.DataFrame(rows)
    metric_cols = ["roc_auc", "pr_auc", "f1", "precision", "recall"]
    df_long = df.melt(
        id_vars=["model"], value_vars=metric_cols,
        var_name="metric", value_name="value",
    )
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=df_long, x="metric", y="value",
                hue="model", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_title("Model comparison on held-out test set")
    ax.set_ylabel("Score")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_feature_importance_tree(
    pipeline, out_path: str | Path, top_n: int = 20,
) -> None:
    """For tree models, plot the top-N feature importances."""
    clf = pipeline.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return

    pre = pipeline.named_steps["preprocess"]
    feat_names = pre.get_feature_names_out()
    imp = clf.feature_importances_
    order = np.argsort(imp)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(
        x=imp[order],
        y=[feat_names[i] for i in order],
        ax=ax, color="#3a86ff",
    )
    ax.set_title(f"Top {top_n} feature importances")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def find_best_threshold_by_f1(pipeline, X_val, y_val) -> float:
    """Search probability thresholds in [0.1, 0.9] for maximum F1."""
    proba = pipeline.predict_proba(X_val)[:, 1]
    grid = np.linspace(0.1, 0.9, 81)
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        pred = (proba >= t).astype(int)
        f = f1_score(y_val, pred, zero_division=0)
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t
