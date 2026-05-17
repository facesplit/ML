# Customer Churn Prediction — Advanced ML Final Project

https://youtu.be/UYOAciNg2ik

End-to-end machine-learning pipeline for the Advanced Machine Learning
final project. Topic: **Project 1 — Customer Churn Prediction**.
Training data: **IBM Telco Customer Churn** (7,043 customers, public).
Inference data: **synthetic Kazakhstan-style telecom subscribers**
(1,500 customers, calibrated to Kazakhstani operator / region / KZT
tariff distributions).

## Headline results

| Model                       | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 |
| --------------------------- | ---------- | ------------ | ----------- | ------- |
| **Logistic Regression**     | **0.8452** | **0.8401**   | 0.6346      | 0.6130  |
| Random Forest               | 0.8397     | 0.8363       | 0.6389      | 0.6017  |
| XGBoost                     | 0.8310     | 0.8333       | 0.6335      | 0.5879  |
| LightGBM                    | 0.8229     | 0.8224       | 0.6074      | 0.5535  |
| Decision Tree (baseline)    | 0.8092     | 0.8038       | 0.5999      | 0.5834  |

After **sigmoid (Platt) calibration** the deployable Logistic Regression
pipeline preserves ROC-AUC at 0.8409 while shrinking the mean predicted
probability from 0.40 (uncalibrated, SMOTE-biased) to 0.27 — within 1 pp
of the empirical Telco churn rate of 0.265.

## Repository layout

```
final_project/
├── data/
│   ├── train_dataset.csv                       # IBM Telco (public)
│   └── kazakhstan_inference_dataset.csv        # synthetic KZ subs
├── notebooks/
│   ├── final_project.ipynb                     # executable narrative
│   └── final_project.html                      # rendered companion
├── src/
│   ├── preprocessing.py                        # ColumnTransformer + FE
│   ├── training.py                             # 5-model zoo, CV + fit
│   ├── evaluation.py                           # metrics + figures
│   ├── inference.py                            # KZ inference runner
│   ├── run_evaluation.py                       # full evaluation runner
│   ├── run_kazakhstan_analysis.py              # KZ business figures
│   ├── generate_kazakhstan_dataset.py          # synthetic-data generator
│   ├── build_notebook.py                       # rebuilds the .ipynb
│   └── build_documentation.py                  # builds the PDF report
├── results/
│   ├── metrics.csv                             # held-out test metrics
│   ├── best_threshold.json                     # F1-tuned threshold
│   ├── calibration_metrics.json
│   ├── kz_inference_summary.csv
│   ├── kz_operator_breakdown.csv
│   ├── predictions.csv                         # KZ predictions
│   └── figures/                                # 12 PNG figures
├── models/
│   ├── best_model.pkl                          # calibrated deployable
│   ├── cv_results.csv
│   ├── split.npz
│   └── training_summary.json
├── documentation/
│   └── Project_Documentation.pdf               # 13-page report
├── presentation/
│   └── video_link.txt                          # to be filled with link
└── README.md
```

## Reproducibility

All entry points use `random_state=42`.

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Re-)generate the synthetic Kazakhstan inference dataset
python -m src.generate_kazakhstan_dataset

# 3. Train the 5-model zoo + persist the best pipeline
python -m src.training

# 4. Full evaluation (figures, metrics, calibration, threshold tuning)
python -m src.run_evaluation

# 5. Inference on the Kazakhstan dataset
python -m src.inference

# 6. Kazakhstan business analysis figures
python -m src.run_kazakhstan_analysis

# 7. Re-generate the Jupyter notebook
python -m src.build_notebook

# 8. Re-build the project documentation PDF
python -m src.build_documentation
```

## Pipeline summary

1. **Preprocessing.** `ColumnTransformer` with median-imputed +
   `StandardScaler` numerics, most-frequent-imputed + `OneHotEncoder`
   categoricals.
2. **Feature engineering.** `AvgChargesPerMonth`, `TenureGroup_num`,
   `NumServices`, `HasFiber`, `AutoPayment`.
3. **Class imbalance.** SMOTE applied inside an `imblearn.Pipeline`
   after preprocessing.
4. **Models.** 2 baselines (Logistic Regression, Decision Tree) +
   3 advanced (Random Forest, XGBoost, LightGBM).
5. **Selection.** 5-fold stratified CV ROC-AUC; best model is
   re-fit and Platt-calibrated against a 20 % held-out slice.
6. **Threshold tuning.** F1-optimal threshold grid search.
7. **Explainability.** SHAP TreeExplainer on the Random Forest
   pipeline + tree feature-importance plots for RF and XGBoost.
8. **Inference.** Calibrated pipeline applied to the Kazakhstan
   dataset; outputs probabilities, hard predictions, risk bands,
   per-operator and per-region aggregations, and revenue-at-risk.

## Kazakhstan dataset

The Kazakhstan inference dataset is **synthetic** (no real personal
data) but distributionally calibrated to the Kazakhstani telecom
market. Generation parameters are documented in
`src/generate_kazakhstan_dataset.py`:

- **Operators** (4): Kcell, Beeline KZ, Tele2/Altel, Activ — shares
  30 / 30 / 25 / 15 %.
- **Regions** (17): Almaty city, Astana, Shymkent, and 14 oblasts,
  weighted by Kazakhstan Bureau of National Statistics population
  shares.
- **Languages**: Kazakh / Russian / Bilingual (45 / 30 / 25 %).
- **Tariffs**: drawn in **KZT** with realistic mass-market ARPU
  distribution; converted to USD-equivalent at 470 KZT/USD for
  feeding the Telco-trained model.

The synthetic profile is biased toward Kazakhstani realities — large
prepaid-equivalent share, high fibre adoption in cities, bimodal
tenure with a substantial under-12-month subscriber pool.

## Key outputs

- `documentation/Project_Documentation.pdf` — 13-page academic report
  (all 18 spec sections).
- `notebooks/final_project.ipynb` — executable narrative with
  embedded plots.
- `results/predictions.csv` — Kazakhstan inference predictions:
  `customerID, …, churn_proba, churn_pred, risk_band, model_used`.
- `results/figures/` — 12 PNG figures (model comparison, ROC/PR,
  confusion matrices, calibration curve, SHAP, KZ business charts).
- `models/best_model.pkl` — pickled, calibrated, deployable pipeline.

## References

The full reference list (10 entries) is in
`documentation/Project_Documentation.pdf`. Primary sources:

- IBM Telco Customer Churn dataset (Kaggle / IBM sample data).
- Verbeke et al. (2012) — telecom churn prediction.
- Lundberg & Lee (2017) — SHAP.
- Chawla et al. (2002) — SMOTE.
- Niculescu-Mizil & Caruana (2005) — probability calibration.
- Bureau of National Statistics of the Republic of Kazakhstan
  (population reference data).

## License & data

Code is released for academic review. The IBM Telco dataset is
distributed by IBM as sample data for educational use. The
Kazakhstan dataset is fully synthetic and contains no personal data.
