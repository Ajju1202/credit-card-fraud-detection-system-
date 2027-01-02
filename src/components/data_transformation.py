"""Data transformation component with leakage-free numeric preprocessing."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.components.data_ingestion import TARGET_COL
from src.utils import save_object

LOGGER = logging.getLogger(__name__)


@dataclass
class DataTransformationConfig:
    """Configuration for saving the fitted preprocessing pipeline."""

    preprocessor_path: Path = Path("artifacts") / "preprocessor.joblib"


class DataTransformation:
    """Fits median imputation and standard scaling strictly on training features."""

    def __init__(self, config: DataTransformationConfig | None = None) -> None:
        self.config = config or DataTransformationConfig()

    @staticmethod
    def build_preprocessor() -> Pipeline:
        """Build the numeric preprocessing pipeline."""
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

    def initiate_data_transformation(
        self,
        train_path: Path,
        test_path: Path,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Path, list[str]]:
        """Load train/test CSVs, fit preprocessor on train only, and persist artifact."""
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        if train_df.empty or test_df.empty:
            raise ValueError("Both train and test splits must be non-empty.")
        if TARGET_COL not in train_df.columns or TARGET_COL not in test_df.columns:
            raise ValueError(f"Both train and test splits must contain '{TARGET_COL}'.")
        if train_df[TARGET_COL].isna().any() or test_df[TARGET_COL].isna().any():
            raise ValueError(f"Target column '{TARGET_COL}' must not contain missing values.")

        feature_columns = [col for col in train_df.columns if col != TARGET_COL]
        missing_in_test = [col for col in feature_columns if col not in test_df.columns]
        if missing_in_test:
            raise ValueError(f"Test split is missing feature columns: {missing_in_test}")

        X_train = train_df[feature_columns]
        y_train = train_df[TARGET_COL].astype(int).to_numpy()
        X_test = test_df[feature_columns]
        y_test = test_df[TARGET_COL].astype(int).to_numpy()

        preprocessor = self.build_preprocessor()
        X_train_transformed = preprocessor.fit_transform(X_train)
        X_test_transformed = preprocessor.transform(X_test)

        save_object(
            self.config.preprocessor_path,
            {"preprocessor": preprocessor, "feature_columns": feature_columns},
        )
        LOGGER.info(
            "Saved fitted preprocessor (%d features) to %s",
            len(feature_columns),
            self.config.preprocessor_path,
        )
        return (
            X_train_transformed,
            y_train,
            X_test_transformed,
            y_test,
            self.config.preprocessor_path,
            feature_columns,
        )
