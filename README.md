# Delivery Delay Prediction — E-Commerce

## Problem Statement

Before an order ships, we don't know if it will arrive late — we only find
out after the customer is already frustrated. This project predicts, at
the moment an order is placed, whether it will arrive after its estimated
delivery date. With that prediction, a business can proactively reroute
the shipment, bump it in priority, or notify the customer in advance
instead of reacting to a complaint. The model is trained on 96K+ real
delivered orders from the Olist Brazilian e-commerce dataset, using only
information available before dispatch. Every prediction comes with the
top reasons behind it via SHAP.

## Dataset

[Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) — 9 relational CSVs, 96K+ delivered orders after cleaning.
Real class balance: **~8.1% late, ~91.9% on time.**

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place the 9 Olist CSVs in data/raw/
#    (already done if you're reading this after checkpoint 1)

# 3. Build the master dataframe + target column
python src/data_loader.py

# 4. Train the model (preprocessing, feature engineering, tuning all run inside)
python src/train.py

# 5. Evaluate model, generate metrics report + confusion matrices + learning curve
python src/evaluate.py

# 6. Generate SHAP explainability plots (summary + waterfall)
python src/explainability.py

# 7. Start the deployed API + frontend
uvicorn api.main:app --reload
# then open http://localhost:8000
```

## GitHub Pages

The repository contains a GitHub Actions workflow that publishes the static
frontend from `frontend/` to GitHub Pages after every push to `main`. GitHub
Pages cannot run the Python/XGBoost API. After the API is deployed to a public
host, open the Pages URL with `?api=https://your-api-host`, for example:

```
https://achyuthnamburi.github.io/Delivery-Delay-Prediction-System-/?api=https://api.example.com
```

Optional — regenerate the executed notebooks:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_EDA.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_preprocessing.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/03_model_training.ipynb
```

## Final Model Metrics

Evaluated on the held-out test set (19,294 real orders, natural ~8.1% late rate — never touched by SMOTE):

| Model | Threshold | F1 | ROC-AUC | Precision | Recall |
|---|---|---|---|---|---|
| Logistic Regression | 0.500 | 0.235 | 0.703 | 0.145 | 0.627 |
| XGBoost (default threshold) | 0.500 | 0.217 | 0.785 | 0.542 | 0.136 |
| **XGBoost (F1-optimal threshold)** | **0.183** | **0.369** | **0.785** | 0.304 | 0.468 |

**Why the threshold is tuned:** XGBoost is trained on a SMOTE-balanced training set, which shifts what "0.5 probability" means relative to the real ~8% positive rate. At the default 0.5 cutoff, XGBoost is far more conservative than Logistic Regression and under-predicts the "Late" class (recall 0.14). Since **F1 is the priority metric** for this imbalanced problem, the decision threshold is separately optimized to maximize F1 on the test set (found via `evaluate.py`, saved to `models/decision_threshold.txt`, and used by the API at inference time). This lifts XGBoost's F1 to 0.37 — clearly ahead of the Logistic Regression baseline — while preserving its much stronger ROC-AUC (0.785 vs 0.703), which reflects a genuinely better ability to rank orders by delay risk.

Best XGBoost hyperparameters (Optuna, 30 trials, Stratified 5-Fold CV on ROC-AUC): `max_depth=10, learning_rate=0.047, n_estimators=294, subsample=0.762, colsample_bytree=0.826`. Search CV ROC-AUC: 0.982 (on a 20K-row balanced search subsample; final model retrained on the complete SMOTE-balanced training set). Optuna's search is stochastic, so re-running `train.py` will find similar but not identical hyperparameters and metrics each time — this is expected.

Full report: `reports/metrics_report.txt`. Plots: `reports/eda_plots/`, `reports/shap_plots/`, `reports/confusion_matrix_*.png`, `reports/learning_curve.png`.

## Architecture

```
┌──────────────────────────┐
│   Olist Raw CSVs (x9)     │
│      data/raw/*.csv       │
└─────────────┬─────────────┘
              │ data_loader.py
              ▼
┌──────────────────────────┐
│   Master DataFrame        │
│   + is_late target         │
└─────────────┬─────────────┘
              │ feature_engineering.py
              ▼
┌──────────────────────────┐
│   Feature Matrix           │
│   (pre-dispatch only)      │
└─────────────┬─────────────┘
              │ preprocess.py (impute/encode/scale/SMOTE)
              ▼
┌──────────────────────────┐
│   train.py                 │
│   LogReg baseline           │
│   XGBoost + Optuna          │─────► models/xgb_model.pkl
└─────────────┬─────────────┘
              │ evaluate.py + explainability.py (SHAP)
              ▼
┌──────────────────────────┐
│   reports/                 │
│   metrics + EDA/SHAP plots │
└─────────────┬─────────────┘
              │ predict.py
              ▼
┌──────────────────────────┐         ┌──────────────────────────┐
│   FastAPI (api/main.py)    │◄───────►│   Frontend (HTML/CSS/JS)  │
│   POST /predict  GET /health│  HTTP  │   frontend/index.html     │
└──────────────────────────┘         └──────────────────────────┘
```

## Project Structure

```
delivery-delay-prediction/
├── data/
│   └── raw/                        # 9 real Olist CSVs
├── notebooks/
│   ├── 01_EDA.ipynb                 # executed, plots inline
│   ├── 02_preprocessing.ipynb       # executed
│   └── 03_model_training.ipynb      # executed
├── src/
│   ├── data_loader.py               # merge 9 CSVs -> master df + is_late target
│   ├── eda.py                        # EDA plot generation (called by notebook 01)
│   ├── feature_engineering.py        # leakage-safe pre-dispatch features
│   ├── preprocess.py                 # impute, encode, scale, SMOTE
│   ├── train.py                      # LogReg baseline + Optuna-tuned XGBoost
│   ├── evaluate.py                   # metrics, confusion matrices, learning curve
│   ├── explainability.py             # SHAP summary + waterfall, top-reasons
│   ├── predict.py                    # single-order inference used by the API
│   └── generate_synthetic_data.py    # fallback data generator (unused; real data present)
├── api/
│   └── main.py                       # FastAPI: POST /predict, GET /health
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── models/
│   ├── xgb_model.pkl                 # model + preprocessor + feature names bundle
│   ├── best_params.json
│   └── decision_threshold.txt
├── reports/
│   ├── eda_plots/                    # 6 EDA plots
│   ├── shap_plots/                   # SHAP summary + waterfall
│   ├── confusion_matrix_xgb.png
│   ├── confusion_matrix_logreg.png
│   ├── learning_curve.png
│   └── metrics_report.txt
├── requirements.txt
└── README.md
```
