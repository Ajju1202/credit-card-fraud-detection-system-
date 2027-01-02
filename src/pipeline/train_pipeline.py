"""End-to-end training pipeline CLI for credit card fraud detection."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from src.components.data_ingestion import DataIngestion, DataIngestionConfig
from src.components.data_transformation import DataTransformation, DataTransformationConfig
from src.components.model_trainer import ModelTrainer, ModelTrainerConfig
from src.logger import configure_logging


def run_training_pipeline(
    data_csv: Path,
    artifacts_dir: Path = Path("artifacts"),
    test_size: float = 0.2,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run ingestion, preprocessing, OOF-validated model selection, and artifact persistence."""
    if cv_folds < 0 or cv_folds == 1:
        raise ValueError(f"cv_folds must be 0 or >= 2, got {cv_folds}")

    ingestion = DataIngestion(
        DataIngestionConfig(
            source_path=data_csv,
            artifacts_dir=artifacts_dir,
            test_size=test_size,
            random_state=random_state,
        )
    )
    train_path, test_path = ingestion.initiate_data_ingestion()

    transformation = DataTransformation(
        DataTransformationConfig(preprocessor_path=artifacts_dir / "preprocessor.joblib")
    )
    X_train, y_train, X_test, y_test, preprocessor_path, feature_columns = (
        transformation.initiate_data_transformation(train_path, test_path)
    )
    X_train_raw = pd.read_csv(train_path)[feature_columns] if cv_folds >= 2 else None

    trainer = ModelTrainer(
        ModelTrainerConfig(
            model_path=artifacts_dir / "model.joblib",
            metrics_path=artifacts_dir / "metrics.json",
            feature_importance_path=artifacts_dir / "feature_importance.csv",
            random_state=random_state,
        )
    )
    summary = trainer.initiate_model_trainer(
        X_train,
        y_train,
        X_test,
        y_test,
        X_train_raw=X_train_raw,
        cv_folds=cv_folds,
        feature_names=feature_columns,
    )
    summary["preprocessor_path"] = str(preprocessor_path)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train supervised credit card fraud detection models."
    )
    parser.add_argument("--data-csv", type=Path, required=True, help="Path to creditcard.csv")
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts"), help="Directory for saved artifacts")
    parser.add_argument("--test-size", type=float, default=0.2, help="Fraction held out for testing")
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Stratified K-Fold count for OOF PR-AUC selection & threshold tuning (0 disables CV)",
    )
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--log-dir", type=Path, default=None, help="Optional directory to write a log file")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    configure_logging(log_dir=args.log_dir)
    summary = run_training_pipeline(
        data_csv=args.data_csv,
        artifacts_dir=args.artifacts_dir,
        test_size=args.test_size,
        cv_folds=args.cv_folds,
        random_state=args.random_state,
    )
    print(f"Best model:            {summary['best_model']}")
    print(f"Selection metric:      {summary['selection_metric']}")
    print(f"Recommended threshold: {summary['recommended_threshold']:.4f} ({summary['threshold_source']})")
    if "feature_importance_path" in summary:
        print(f"Feature importance:    {summary['feature_importance_path']}")
    print(f"Metrics:               {summary['best_metrics']}")


if __name__ == "__main__":
    main()
