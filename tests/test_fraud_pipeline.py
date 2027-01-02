"""Offline unit and end-to-end tests for the fraud detection pipeline."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from setup import get_requirements
from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import find_best_f1_threshold
from src.exception import CustomException
from src.logger import configure_logging
from src.pipeline import predict_pipeline as predict_module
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


def test_configure_logging_writes_optional_file_without_duplicate_stream_handlers(
    tmp_path: Path,
) -> None:
    root = logging.getLogger()
    before_streams = sum(1 for h in root.handlers if type(h) is logging.StreamHandler)
    log_dir = tmp_path / "logs"
    log_path = configure_logging(log_dir=log_dir)
    configure_logging(log_dir=None)
    after_streams = sum(1 for h in root.handlers if type(h) is logging.StreamHandler)

    assert log_path is not None
    assert log_path.is_file()
    assert after_streams == max(before_streams, 1)


def test_data_ingestion_validates_target_and_splits_stratified(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="creditcard.csv"):
        DataIngestion(DataIngestionConfig(source_path=tmp_path / "missing.csv")).initiate_data_ingestion()

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"V1": [1.0, 2.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Class"):
        DataIngestion(DataIngestionConfig(source_path=bad_csv)).initiate_data_ingestion()

    nan_target_csv = tmp_path / "nan_target.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [0, np.nan]}).to_csv(nan_target_csv, index=False)
    with pytest.raises(ValueError, match="missing values"):
        DataIngestion(DataIngestionConfig(source_path=nan_target_csv)).initiate_data_ingestion()

    non_binary_csv = tmp_path / "non_binary.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [0, 2]}).to_csv(non_binary_csv, index=False)
    with pytest.raises(ValueError, match="binary target"):
        DataIngestion(DataIngestionConfig(source_path=non_binary_csv)).initiate_data_ingestion()

    single_row_csv = tmp_path / "single.csv"
    pd.DataFrame({"V1": [1.0], "Class": [0]}).to_csv(single_row_csv, index=False)
    with pytest.raises(ValueError, match="at least 2 rows"):
        DataIngestion(DataIngestionConfig(source_path=single_row_csv)).initiate_data_ingestion()

    str_feat_csv = tmp_path / "str_feat.csv"
    pd.DataFrame({"V1": ["a", "b"], "Class": [0, 1]}).to_csv(str_feat_csv, index=False)
    with pytest.raises(ValueError, match="numeric"):
        DataIngestion(DataIngestionConfig(source_path=str_feat_csv)).initiate_data_ingestion()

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


def test_find_best_f1_threshold_handles_skewed_and_single_class() -> None:
    y_true = np.array([0, 0, 0, 1, 1])
    y_proba = np.array([0.05, 0.12, 0.25, 0.35, 0.42])
    threshold = find_best_f1_threshold(y_true, y_proba)
    assert 0.25 < threshold <= 0.35
    assert find_best_f1_threshold(np.zeros(5), np.linspace(0, 1, 5)) == 0.5


def test_data_transformation_imputes_and_fits_train_only(tmp_path: Path) -> None:
    empty_train = tmp_path / "empty_train.csv"
    empty_test = tmp_path / "empty_test.csv"
    pd.DataFrame(columns=["V1", "Class"]).to_csv(empty_train, index=False)
    pd.DataFrame({"V1": [1.0], "Class": [0]}).to_csv(empty_test, index=False)
    with pytest.raises(ValueError, match="non-empty"):
        DataTransformation(
            DataTransformationConfig(preprocessor_path=tmp_path / "p1.joblib")
        ).initiate_data_transformation(empty_train, empty_test)

    nan_train = tmp_path / "nan_train.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [0.0, np.nan]}).to_csv(nan_train, index=False)
    with pytest.raises(ValueError, match="missing values"):
        DataTransformation(
            DataTransformationConfig(preprocessor_path=tmp_path / "p2.joblib")
        ).initiate_data_transformation(nan_train, empty_test)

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


def test_train_and_predict_pipeline_end_to_end_with_oof_cv_and_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df = _make_synthetic_fraud_df()
    csv_path = tmp_path / "creditcard.csv"
    df.to_csv(csv_path, index=False)

    artifacts_dir = tmp_path / "artifacts"
    with pytest.raises(ValueError, match="cv_folds"):
        run_training_pipeline(data_csv=csv_path, artifacts_dir=artifacts_dir, cv_folds=1)

    summary = run_training_pipeline(
        data_csv=csv_path,
        artifacts_dir=artifacts_dir,
        test_size=0.25,
        cv_folds=3,
        random_state=42,
    )

    assert summary["best_model"] in {"LogisticRegression", "RandomForest", "HistGradientBoosting"}
    assert summary["selection_metric"] == "oof_pr_auc"
    assert summary["threshold_source"] == "oof_train"
    assert summary["best_metrics"]["pr_auc"] > 0.85
    assert "oof_pr_auc" in summary["best_metrics"]
    assert "oof_roc_auc" in summary["best_metrics"]
    assert "alert_rate" in summary["best_metrics"]
    assert 0.0 <= summary["recommended_threshold"] <= 1.0
    assert len(summary["confusion_matrix_at_recommended_threshold"]) == 2

    imp_path = artifacts_dir / "feature_importance.csv"
    assert imp_path.is_file()
    imp_df = pd.read_csv(imp_path)
    assert list(imp_df.columns) == ["feature", "importance"]
    assert len(imp_df) == df.shape[1] - 1

    metrics_file = artifacts_dir / "metrics.json"
    saved_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    assert saved_metrics["recommended_threshold"] == pytest.approx(summary["recommended_threshold"])
    assert saved_metrics["threshold_source"] == "oof_train"
    assert "metrics_at_recommended_threshold" in saved_metrics

    real_loader = predict_module.load_object
    load_calls = 0

    def counting_loader(path: Path):
        nonlocal load_calls
        load_calls += 1
        return real_loader(path)

    monkeypatch.setattr(predict_module, "load_object", counting_loader)

    predictor = PredictPipeline(
        model_path=artifacts_dir / "model.joblib",
        preprocessor_path=artifacts_dir / "preprocessor.joblib",
        metrics_path=metrics_file,
    )
    sample = df.drop(columns=["Class"]).head(10)
    scored_auto = predictor.predict(sample, threshold=None)
    scored_sorted = predictor.predict(sample, threshold=0.5, sort_by_risk=True)

    assert load_calls == 2  # preprocessor + model loaded once and cached across calls
    assert len(scored_auto) == 10
    assert np.allclose(scored_auto["threshold_used"], summary["recommended_threshold"])
    assert np.allclose(scored_sorted["threshold_used"], 0.5)
    assert scored_sorted["fraud_probability"].is_monotonic_decreasing
    assert ((scored_auto["fraud_probability"] >= 0.0) & (scored_auto["fraud_probability"] <= 1.0)).all()
    assert set(scored_auto["predicted_class"]).issubset({0, 1})

    with pytest.raises(ValueError, match="missing required columns"):
        predictor.predict(sample.drop(columns=["Amount"]))
    with pytest.raises(ValueError, match="threshold"):
        predictor.predict(sample, threshold=1.5)

    bad_metrics = tmp_path / "bad_metrics.json"
    bad_metrics.write_text("{invalid json", encoding="utf-8")
    bad_predictor = PredictPipeline(
        model_path=artifacts_dir / "model.joblib",
        preprocessor_path=artifacts_dir / "preprocessor.joblib",
        metrics_path=bad_metrics,
    )
    with pytest.raises(ValueError, match="Failed to parse metrics JSON"):
        bad_predictor.resolve_threshold(None)
