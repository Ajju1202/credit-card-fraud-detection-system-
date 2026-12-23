"""Model training and evaluation component for imbalanced fraud detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.utils import evaluate_binary_classifier, save_json, save_object

LOGGER = logging.getLogger(__name__)


@dataclass
class ModelTrainerConfig:
    """Configuration for model and metrics output locations."""

    model_path: Path = Path("artifacts") / "model.joblib"
    metrics_path: Path = Path("artifacts") / "metrics.json"
    random_state: int = 42


class ModelTrainer:
    """Trains class-imbalance-aware classifiers and selects the best by PR-AUC."""

    def __init__(self, config: ModelTrainerConfig | None = None) -> None:
        self.config = config or ModelTrainerConfig()

    def build_models(self) -> dict[str, Any]:
        """Return candidate classifiers tuned for reproducibility and class imbalance."""
        seed = self.config.random_state
        return {
            "LogisticRegression": LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100,
                max_depth=12,
                class_weight="balanced",
                random_state=seed,
                n_jobs=-1,
            ),
            "HistGradientBoosting": HistGradientBoostingClassifier(
                max_iter=100,
                class_weight="balanced",
                random_state=seed,
            ),
        }

    def initiate_model_trainer(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> dict[str, Any]:
        """Fit candidate models, select the highest PR-AUC model, and persist artifacts."""
        if len(np.unique(y_train)) < 2:
            raise ValueError("Training target must contain both normal (0) and fraud (1) classes.")

        models = self.build_models()
        results: dict[str, dict[str, float]] = {}
        fitted_models: dict[str, Any] = {}

        for name, model in models.items():
            LOGGER.info("Training %s...", name)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_binary_classifier(y_test, y_pred, y_proba)
            results[name] = metrics
            fitted_models[name] = model
            LOGGER.info(
                "%s | PR-AUC=%.4f ROC-AUC=%.4f F1=%.4f Recall=%.4f",
                name,
                metrics["pr_auc"],
                metrics["roc_auc"],
                metrics["f1"],
                metrics["recall"],
            )

        def _selection_key(model_name: str) -> tuple[float, float]:
            m = results[model_name]
            pr = m["pr_auc"] if not np.isnan(m["pr_auc"]) else -1.0
            return (pr, m["f1"])

        best_model_name = max(results, key=_selection_key)
        best_model = fitted_models[best_model_name]

        save_object(self.config.model_path, best_model)
        summary: dict[str, Any] = {
            "best_model": best_model_name,
            "best_metrics": results[best_model_name],
            "all_models": results,
            "model_path": str(self.config.model_path),
        }
        save_json(self.config.metrics_path, summary)
        LOGGER.info("Selected best model: %s -> %s", best_model_name, self.config.model_path)
        return summary
