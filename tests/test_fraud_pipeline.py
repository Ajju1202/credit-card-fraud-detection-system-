"""Offline unit and end-to-end tests for the fraud detection pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from setup import get_requirements
from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.exception import CustomException
from src.logger import configure_logging
from src.pipeline.predict_pipeline import PredictPipeline
from src.pipeline.train_pipeline import run_training_pipeline


def _make_synthetic_fraud_df(n_normal: int = 160, n_fraud: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 6))
    fraud = rng.normal(loc=3.5, scale=0.9, size=(n_fraud, 6))
    features = np.vstack([normal, fraud])
    labels = np.array([0] * n_normal + [1] * n_fraud)

    df = pd.DataFrame(features, columns=[f"V{i}" for i in range(1, 7)])
    df.insert(0, "Time", np.arange(len(df), dtype=float))
    df["Amount"] = rng.uniform(5.0, 500.0, size=len(df))
    df["Class"] = labels
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def test_get_requirements_skips_blanks_comments_and_editable(tmp_path: Path) -> None:
    req_file = tmp_path / "requirements.txt"
    req_file.write_text("# core\npandas>=2.2\n\n  numpy>=1.26  \n-e .\n", encoding="utf-8")
    assert get_requirements(req_file) == ["pandas>=2.2", "numpy>=1.26"]


def test_custom_exception_handles_with_and_without_traceback() -> None:
    outside = CustomException("outside except", sys)
    assert "outside except" in str(outside)

    try:
        raise ValueError("boom")
    except ValueError as err:
        inside = CustomException(err, sys)
    assert "boom" in str(inside)
    assert "test_fraud_pipeline.py" in str(inside)


def test_configure_logging_writes_optional_file(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    log_path = configure_logging(log_dir=log_dir)
    assert log_path is not None
    assert log_path.is_file()


def test_data_ingestion_validates_and_splits_stratified(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="creditcard.csv"):
        DataIngestion(DataIngestionConfig(source_path=tmp_path / "missing.csv")).initiate_data_ingestion()

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"V1": [1.0, 2.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Class"):
        DataIngestion(DataIngestionConfig(source_path=bad_csv)).initiate_data_ingestion()

    df = _make_synthetic_fraud_df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    csv_path = tmp_path / "creditcard.csv"
    df.to_csv(csv_path, index=False)

    artifacts_dir = tmp_path / "artifacts"
    train_path, test_path = DataIngestion(
        DataIngestionConfig(source_path=csv_path, artifacts_dir=artifacts_dir, test_size=0.2, random_state=42)
    ).initiate_data_ingestion()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    assert len(train_df) + len(test_df) == 180
    assert test_df["Class"].sum() == 4


def test_data_transformation_imputes_and_fits_train_only(tmp_path: Path) -> None:
    df = _make_synthetic_fraud_df()
    df.loc[0, "Amount"] = np.nan
    csv_path = tmp_path / "creditcard.csv"
    df.to_csv(csv_path, index=False)

    artifacts_dir = tmp_path / "artifacts"
    train_path, test_path = DataIngestion(
        DataIngestionConfig(source_path=csv_path, artifacts_dir=artifacts_dir, test_size=0.25, random_state=42)
    ).initiate_data_ingestion()

    X_train, y_train, X_test, y_test, prep_path, feature_cols = DataTransformation(
        DataTransformationConfig(preprocessor_path=artifacts_dir / "preprocessor.joblib")
    ).initiate_data_transformation(train_path, test_path)

    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
    assert len(y_train) == 135
    assert len(y_test) == 45
    assert "Class" not in feature_cols
    assert prep_path.is_file()
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-7)


def test_train_and_predict_pipeline_end_to_end(tmp_path: Path) -> None:
    df = _make_synthetic_fraud_df()
    csv_path = tmp_path / "creditcard.csv"
    df.to_csv(csv_path, index=False)

    artifacts_dir = tmp_path / "artifacts"
    summary = run_training_pipeline(
        data_csv=csv_path,
        artifacts_dir=artifacts_dir,
        test_size=0.25,
        random_state=42,
    )

    assert summary["best_model"] in {"LogisticRegression", "RandomForest", "HistGradientBoosting"}
    assert summary["best_metrics"]["pr_auc"] > 0.85

    metrics_file = artifacts_dir / "metrics.json"
    assert metrics_file.is_file()
    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved_metrics["best_model"] == summary["best_model"]

    predictor = PredictPipeline(
        model_path=artifacts_dir / "model.joblib",
        preprocessor_path=artifacts_dir / "preprocessor.joblib",
    )
    sample = df.drop(columns=["Class"]).head(10)
    scored = predictor.predict(sample, threshold=0.5)
    assert len(scored) == 10
    assert ((scored["fraud_probability"] >= 0.0) & (scored["fraud_probability"] <= 1.0)).all()
    assert set(scored["predicted_class"]).issubset({0, 1})

    with pytest.raises(ValueError, match="missing required columns"):
        predictor.predict(sample.drop(columns=["Amount"]))
    with pytest.raises(ValueError, match="threshold"):
        predictor.predict(sample, threshold=1.5)
