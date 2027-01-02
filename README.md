# End-to-End Credit Card Fraud Detection System

A modular, supervised Machine Learning pipeline for detecting fraudulent credit card transactions, built with reproducible data ingestion, leakage-free preprocessing, imbalance-aware model selection (PR-AUC), batch scoring, automated tests, and GitHub Actions CI.

---

## Key Features

- **Data Ingestion** ([`src/components/data_ingestion.py`](src/components/data_ingestion.py)) — validates required `Class` target column (no missing values, strictly binary `{0, 1}`), minimum row count, numeric feature dtypes, removes exact duplicates, and creates stratified train/test CSV splits.
- **Data Transformation** ([`src/components/data_transformation.py`](src/components/data_transformation.py)) — validates non-empty splits and non-null targets, then fits median imputation + `StandardScaler` strictly on the training split to prevent data leakage.
- **Model Training, OOF CV & Unbiased Threshold Tuning** ([`src/components/model_trainer.py`](src/components/model_trainer.py)) — trains class-imbalance-aware `LogisticRegression`, `RandomForestClassifier`, and `HistGradientBoostingClassifier`, computes leakage-free Stratified K-Fold out-of-fold probabilities (`--cv-folds`, default `5`), selects the best model by **OOF PR-AUC** (with holdout fallback when CV is disabled), tunes the optimal F1 threshold strictly on out-of-fold training predictions (avoiding test-set leakage), extracts ranked feature importances (`artifacts/feature_importance.csv`), and saves `artifacts/model.joblib` + `artifacts/metrics.json` (including `alert_rate`, `threshold_source`, confusion matrix, and thresholded holdout metrics).
- **Batch Inference** ([`src/pipeline/predict_pipeline.py`](src/pipeline/predict_pipeline.py)) — caches loaded artifacts lazily, validates input feature schemas and `metrics.json` parsing, supports explicit `--threshold`, `--use-recommended-threshold`, and `--sort-by-risk`, and exports `fraud_probability`, `predicted_class`, and `threshold_used` to CSV.
- **Safe Logging & Exceptions** ([`src/logger.py`](src/logger.py), [`src/exception.py`](src/exception.py)) — avoids import-time side effects and duplicate handlers, and handles missing tracebacks safely.

---

## Dataset

This project expects a labeled CSV dataset containing numeric transaction features and a binary `Class` column (`0` = Normal, `1` = Fraud), such as the Kaggle [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) dataset (`creditcard.csv`). The dataset is not bundled in this repository.

---

## Installation

```bash
git clone https://github.com/Ajju1202/credit-card-fraud-detection-system-.git
cd credit-card-fraud-detection-system-
pip install -r requirements.txt
```

Optional experimentation libraries (`imbalanced-learn`, `xgboost`, `lightgbm`, `matplotlib`, `seaborn`, `tensorflow`, `jupyter`) are listed in `requirements-optional.txt`.

---

## Usage

### Train the pipeline

```bash
python -m src.pipeline.train_pipeline \
  --data-csv creditcard.csv \
  --artifacts-dir artifacts \
  --test-size 0.2 \
  --cv-folds 5 \
  --random-state 42
```

Add `--log-dir logs` to also save a timestamped log file, or `--cv-folds 0` to disable cross-validation. Outputs created under `artifacts/`:
- `raw.csv`, `train.csv`, `test.csv`
- `preprocessor.joblib`
- `model.joblib`
- `feature_importance.csv`
- `metrics.json` (includes `selection_metric`, `recommended_threshold`, `threshold_source`, `metrics_at_recommended_threshold`, and `confusion_matrix_at_recommended_threshold`)

### Score new transactions

```bash
python -m src.pipeline.predict_pipeline \
  --input-csv new_transactions.csv \
  --output-csv artifacts/predictions.csv \
  --use-recommended-threshold \
  --sort-by-risk
```

*(Or pass `--threshold 0.5` to override with a custom cutoff.)*

---

## Running Tests & Lint

The test suite runs completely offline using synthetic imbalanced transaction data:

```bash
pip install pytest ruff
python -m py_compile setup.py src/logger.py src/exception.py src/utils.py \
  src/components/*.py src/pipeline/*.py tests/test_fraud_pipeline.py
ruff check setup.py src tests
pytest -v
```

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml              # GitHub Actions syntax, lint, and test workflow
├── src/
│   ├── components/
│   │   ├── data_ingestion.py             # Validation, deduplication, stratified split
│   │   ├── data_transformation.py        # Leakage-free imputation & scaling pipeline
│   │   └── model_trainer.py              # Imbalance-aware training & PR-AUC selection
│   ├── pipeline/
│   │   ├── train_pipeline.py             # End-to-end training CLI
│   │   └── predict_pipeline.py           # Batch scoring CLI
│   ├── exception.py                      # Traceback-safe CustomException
│   ├── logger.py                         # Opt-in console/file logging configuration
│   └── utils.py                          # joblib/JSON persistence & binary metrics
├── tests/test_fraud_pipeline.py          # Offline pytest unit & end-to-end tests
├── setup.py                              # Package metadata & requirements parser
├── requirements.txt                      # Core runtime dependencies
├── requirements-optional.txt             # Optional experimentation packages
├── pyproject.toml                        # pytest and ruff configuration
└── README.md
```
