"""Data ingestion component for loading, validating, and splitting fraud data."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

LOGGER = logging.getLogger(__name__)
TARGET_COL = "Class"


@dataclass
class DataIngestionConfig:
    """Configuration for source dataset path and ingested split artifacts."""

    source_path: Path = Path("creditcard.csv")
    artifacts_dir: Path = Path("artifacts")
    test_size: float = 0.2
    random_state: int = 42

    @property
    def raw_data_path(self) -> Path:
        return self.artifacts_dir / "raw.csv"

    @property
    def train_data_path(self) -> Path:
        return self.artifacts_dir / "train.csv"

    @property
    def test_data_path(self) -> Path:
        return self.artifacts_dir / "test.csv"


class DataIngestion:
    """Validates, deduplicates, splits, and saves transaction datasets."""

    def __init__(self, config: DataIngestionConfig | None = None) -> None:
        self.config = config or DataIngestionConfig()

    def initiate_data_ingestion(self) -> tuple[Path, Path]:
        """Load the source CSV, write raw/train/test splits, and return split paths."""
        source = Path(self.config.source_path)
        if not source.is_file():
            raise FileNotFoundError(
                f"Dataset not found at '{source}'. Download creditcard.csv from "
                "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and pass --data-csv."
            )
        if not 0.0 < self.config.test_size < 1.0:
            raise ValueError(f"test_size must be between 0 and 1, got {self.config.test_size}")

        df = pd.read_csv(source)
        if df.empty:
            raise ValueError(f"Dataset '{source}' is empty.")
        if TARGET_COL not in df.columns:
            raise ValueError(f"Dataset '{source}' is missing target column '{TARGET_COL}'.")
        if df.shape[1] < 2:
            raise ValueError("Dataset must contain at least one feature column plus 'Class'.")
        if len(df) < 2:
            raise ValueError("Dataset must contain at least 2 rows to split into train and test.")
        if df[TARGET_COL].isna().any():
            raise ValueError(f"Target column '{TARGET_COL}' contains missing values.")

        feature_columns = [col for col in df.columns if col != TARGET_COL]
        non_numeric = [
            col for col in feature_columns if not pd.api.types.is_numeric_dtype(df[col])
        ]
        if non_numeric:
            raise ValueError(f"Feature columns must be numeric; got non-numeric: {non_numeric}")

        target_values = set(df[TARGET_COL].unique().tolist())
        if not target_values.issubset({0, 1}):
            raise ValueError(
                f"Expected binary target '{TARGET_COL}' in {{0, 1}}, got {sorted(target_values)}"
            )

        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)
        if removed:
            LOGGER.info("Removed %d exact duplicate rows during ingestion", removed)
        if len(df) < 2:
            raise ValueError("Dataset must contain at least 2 unique rows after deduplication.")

        target = df[TARGET_COL].astype(int)
        stratify = target if target.nunique() > 1 and target.value_counts().min() >= 2 else None

        train_df, test_df = train_test_split(
            df,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=stratify,
        )

        self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.config.raw_data_path, index=False)
        train_df.to_csv(self.config.train_data_path, index=False)
        test_df.to_csv(self.config.test_data_path, index=False)

        LOGGER.info(
            "Saved splits: train=%d rows, test=%d rows -> %s",
            len(train_df),
            len(test_df),
            self.config.artifacts_dir,
        )
        return self.config.train_data_path, self.config.test_data_path
