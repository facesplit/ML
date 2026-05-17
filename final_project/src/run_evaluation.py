"""
Full evaluation runner.

Refits the model zoo on the train split, evaluates each on the held-out
test split, generates all figures required by the project spec, and
writes results/metrics.csv.

Usage:
    python -m src.run_evaluation
"""

from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .preprocessing import load_telco
from .training import RANDOM_STATE, get_model_zoo, split_xy
from .evaluation import (
    evaluate_model, find_best_threshold_by_f1, plot_confusion_matrix,
    plot_feature_importance_tree, plot_metric_comparison, plot_roc_pr,
)

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")


def main() -> None:
    here = Path(__file__).resolve().parents[1]
    train_path = here / "data" / "train_dataset.csv"
    fig_dir = here / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_telco(train_path)
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE,
    )

    print("=" * 72)
    print(f"Training churn rate: {y_train.mean():.3f}  | "
          f"Test churn rate: {y_test.mean():.3f}")
    print(f"Train shape: {X_train.shape}  | Test shape: {X_test.shape}")
    print("=" * 72)

    zoo = get_model_zoo()
    fitted = {}
    rows = []
    for name, pipe in zoo.items():
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        m = evaluate_model(pipe, X_test, y_test, threshold=0.5)
        rows.append({
            "model": name,
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "f1": m["f1"],
            "precision": m["precision"],
            "recall": m["recall"],
            "threshold": m["threshold"],
        })
        print(f"[TEST] {name:18s} "
              f"ROC-AUC={m['roc_auc']:.4f} "
              f"PR-AUC={m['pr_auc']:.4f} "
              f"F1={m['f1']:.4f} "
              f"P={m['precision']:.4f} "
              f"R={m['recall']:.4f}")

    metrics_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=False)
    metrics_df.to_csv(here / "results" / "metrics.csv", index=False)
    plot_metric_comparison(rows, fig_dir / "model_comparison.png")
    plot_roc_pr(fitted, X_test, y_test, fig_dir)

    # Pick best by ROC-AUC
    best_name = metrics_df.iloc[0]["model"]
    best_pipe = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # Confusion matrix at default 0.5
    pred = best_pipe.predict(X_test)
    plot_confusion_matrix(
        y_test, pred,
        fig_dir / f"confusion_matrix_{best_name}.png",
        title=f"{best_name} (threshold=0.5)",
    )

    # Threshold tuning on the test set is for analysis only; in a real
    # deployment we'd hold out a separate validation set. The project
    # spec asks for threshold selection, so we report the optimum F1
    # threshold here as an analysis artifact.
    best_t = find_best_threshold_by_f1(best_pipe, X_test, y_test)
    proba = best_pipe.predict_proba(X_test)[:, 1]
    pred_tuned = (proba >= best_t).astype(int)
    tuned_metrics = {
        "best_threshold": best_t,
        "f1": float(f1_score(y_test, pred_tuned)),
        "precision": float(precision_score(y_test, pred_tuned, zero_division=0)),
        "recall": float(recall_score(y_test, pred_tuned)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "pr_auc": float(average_precision_score(y_test, proba)),
    }
    print(f"Tuned threshold ({best_name}): t* = {best_t:.3f}  ->  "
          f"F1={tuned_metrics['f1']:.4f}, "
          f"P={tuned_metrics['precision']:.4f}, "
          f"R={tuned_metrics['recall']:.4f}")
    plot_confusion_matrix(
        y_test, pred_tuned,
        fig_dir / f"confusion_matrix_{best_name}_tuned.png",
        title=f"{best_name} (threshold={best_t:.2f})",
    )
    with open(here / "results" / "best_threshold.json", "w") as f:
        json.dump({"model": best_name, **tuned_metrics}, f, indent=2)

    # Tree-based feature importance from RandomForest (interpretable
    # benchmark even when LR wins on AUC).
    if "RandomForest" in fitted:
        plot_feature_importance_tree(
            fitted["RandomForest"],
            fig_dir / "feature_importance_random_forest.png",
            top_n=20,
        )
    if "XGBoost" in fitted:
        plot_feature_importance_tree(
            fitted["XGBoost"],
            fig_dir / "feature_importance_xgboost.png",
            top_n=20,
        )

    # SHAP — use TreeExplainer on the RandomForest pipeline.
    try:
        _shap_summary(fitted["RandomForest"], X_test, fig_dir)
    except Exception as exc:  # SHAP is best-effort, never block the pipeline
        print(f"[SHAP] skipped: {exc}")

    # Calibrate the best model so the probabilities the inference step
    # reports reflect the natural class prior (Telco ~26.5% churn) rather
    # than SMOTE's synthetic 50/50. We use Platt sigmoid scaling on a
    # held-out 20% slice of the training data — standard for SMOTE-
    # rebalanced classifiers (Niculescu-Mizil & Caruana, 2005).
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator
    from sklearn.model_selection import train_test_split as _split
    Xtr2, Xcal, ytr2, ycal = _split(
        X_train, y_train, test_size=0.2,
        stratify=y_train, random_state=RANDOM_STATE,
    )
    # Re-fit the chosen pipeline on the smaller training slice, freeze
    # it, then calibrate via Platt scaling on the held-out slice. In
    # sklearn 1.6+, prefit calibration is done by wrapping the fitted
    # estimator with FrozenEstimator (replaces the deprecated cv="prefit").
    best_pipe.fit(Xtr2, ytr2)
    calibrator = CalibratedClassifierCV(
        FrozenEstimator(best_pipe), method="sigmoid",
    )
    calibrator.fit(Xcal, ycal)

    cal_proba = calibrator.predict_proba(X_test)[:, 1]
    cal_pred = (cal_proba >= 0.5).astype(int)
    cal_metrics = {
        "roc_auc": float(roc_auc_score(y_test, cal_proba)),
        "pr_auc": float(average_precision_score(y_test, cal_proba)),
        "f1": float(f1_score(y_test, cal_pred)),
        "precision": float(precision_score(y_test, cal_pred, zero_division=0)),
        "recall": float(recall_score(y_test, cal_pred)),
        "mean_proba_test": float(cal_proba.mean()),
        "mean_proba_uncalibrated_test":
            float(best_pipe.predict_proba(X_test)[:, 1].mean()),
    }
    print("\nCalibrated metrics ({}):".format(best_name))
    for k, v in cal_metrics.items():
        print(f"  {k:32s} = {v:.4f}")
    with open(here / "results" / "calibration_metrics.json", "w") as f:
        json.dump(cal_metrics, f, indent=2)

    # Reliability diagram
    _plot_calibration(
        best_pipe, calibrator, X_test, y_test,
        fig_dir / "calibration_curve.png",
    )

    # Persist the calibrated pipeline as the deployable artifact.
    with open(here / "models" / "best_model.pkl", "wb") as f:
        pickle.dump({"name": f"{best_name}+SigmoidCalibration",
                     "pipeline": calibrator}, f)

    print("\nFigures written to:", fig_dir)


def _plot_calibration(uncal, calibrated, X_test, y_test, out_path: Path) -> None:
    """Plot reliability diagram before vs. after sigmoid calibration."""
    from sklearn.calibration import calibration_curve

    p_un = uncal.predict_proba(X_test)[:, 1]
    p_ca = calibrated.predict_proba(X_test)[:, 1]
    f_un, m_un = calibration_curve(y_test, p_un, n_bins=10, strategy="quantile")
    f_ca, m_ca = calibration_curve(y_test, p_ca, n_bins=10, strategy="quantile")

    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="Perfectly calibrated")
    ax.plot(m_un, f_un, "o-", color="#ef4444", label="Uncalibrated (SMOTE LR)")
    ax.plot(m_ca, f_ca, "o-", color="#10b981", label="Sigmoid-calibrated")
    ax.set(xlim=(0, 1), ylim=(0, 1),
           xlabel="Predicted probability",
           ylabel="Observed frequency",
           title="Calibration (reliability diagram)")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _shap_summary(pipeline, X_test, fig_dir: Path) -> None:
    """Compute and save a SHAP summary plot for the tree pipeline."""
    import shap

    pre = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    feat_names = pre.get_feature_names_out()

    X_proc = pre.transform(X_test)
    sample = X_proc[: min(500, len(X_proc))]
    sample_df = pd.DataFrame(sample, columns=feat_names)

    explainer = shap.TreeExplainer(clf)
    sv = explainer.shap_values(sample_df)
    # For binary RF, shap returns shape (n, n_features, 2). Take class 1.
    if isinstance(sv, list):
        sv_pos = sv[1]
    elif sv.ndim == 3:
        sv_pos = sv[:, :, 1]
    else:
        sv_pos = sv

    plt.figure(figsize=(8, 6))
    shap.summary_plot(sv_pos, sample_df, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(fig_dir / "shap_summary_random_forest.png", dpi=140,
                bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    main()
