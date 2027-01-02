"""Model training and evaluation component for imbalanced fraud detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.utils import evaluate_binary_classifier, save_json, save_object

LOGGER = logging.getLogger(__name__)


def find_best_f1_threshold(y_true: np.ndarray, y_proba: np.ndarray) -> float:
    """Return the probability threshold maximizing F1 along the Precision-Recall curve."""
    y_arr = np.asarray(y_true)
    if len(np.unique(y_arr)) < 2:
        return 0.5

    precisions, recalls, thresholds = precision_recall_curve(y_arr, y_proba)
    if len(thresholds) == 0:
        return 0.5

    denom = precisions[:-1] + recalls[:-1]
    f1_scores = np.divide(
        2.0 * precisions[:-1] * recalls[:-1],
        denom,
        out=np.zeros_like(denom, dtype=float),
        where=denom > 0,
    )
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def extract_feature_importance(
    model: Any,
    feature_names: list[str],
    X_eval: np.ndarray | None = None,
    y_eval: np.ndarray | None = None,
    random_state: int = 42,
) -> pd.DataFrame:
    """Extract ranked feature importance via tree attributes, coefficients, or permutation."""
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_[0], dtype=float))
    elif X_eval is not None and y_eval is not None and len(np.unique(y_eval)) == 2:
        perm = permutation_importance(
            model,
            X_eval,
            y_eval,
            scoring="average_precision",
            n_repeats=5,
            random_state=random_state,
            n_jobs=-1,
        )
        importances = np.maximum(np.asarray(perm.importances_mean, dtype=float), 0.0)
    else:
        raise ValueError(f"Unsupported model type for feature importance: {type(model).__name__}")

    if len(importances) != len(feature_names):
        raise ValueError(
            f"Feature importance length ({len(importances)}) != feature_names length ({len(feature_names)})."
        )

    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


@dataclass
class ModelTrainerConfig:
    """Configuration for model, metrics, and feature importance output locations."""

    model_path: Path = Path("artifacts") / "model.joblib"
    metrics_path: Path = Path("artifacts") / "metrics.json"
    feature_importance_path: Path = Path("artifacts") / "feature_importance.csv"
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
        X_train_raw: pd.DataFrame | None = None,
        cv_folds: int = 0,
        feature_names: list[str] | None = None,
    ) -> dict[str, Any]:
        """Fit candidate models, select highest PR-AUC model, tune threshold without leakage, and persist."""
        if cv_folds < 0 or cv_folds == 1:
            raise ValueError(f"cv_folds must be 0 or >= 2, got {cv_folds}")
        y_train_arr = np.asarray(y_train)
        y_test_arr = np.asarray(y_test)
        classes, counts = np.unique(y_train_arr, return_counts=True)
        if len(classes) < 2:
            raise ValueError("Training target must contain both normal (0) and fraud (1) classes.")

        can_run_cv = (
            cv_folds >= 2
            and X_train_raw is not None
            and int(counts.min()) >= cv_folds
        )
        if cv_folds >= 2 and X_train_raw is not None and not can_run_cv:
            LOGGER.warning(
                "Skipping %d-fold OOF CV because minority class has fewer than %d training samples.",
                cv_folds,
                cv_folds,
            )

        cv_splitter = (
            StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.config.random_state)
            if can_run_cv
            else None
        )

        models = self.build_models()
        results: dict[str, dict[str, float]] = {}
        fitted_models: dict[str, Any] = {}
        probabilities_by_model: dict[str, np.ndarray] = {}
        oof_probabilities: dict[str, np.ndarray] = {}

        for name, model in models.items():
            LOGGER.info("Training %s...", name)
            model.fit(X_train, y_train_arr)
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            metrics = evaluate_binary_classifier(y_test_arr, y_pred, y_proba)

            if cv_splitter is not None and X_train_raw is not None:
                cv_pipe = make_pipeline(
                    SimpleImputer(strategy="median"),
                    StandardScaler(),
                    clone(model),
                )
                oof_proba = cross_val_predict(
                    cv_pipe,
                    X_train_raw,
                    y_train_arr,
                    cv=cv_splitter,
                    method="predict_proba",
                    n_jobs=-1,
                )[:, 1]
                oof_probabilities[name] = oof_proba
                metrics["oof_pr_auc"] = float(average_precision_score(y_train_arr, oof_proba))
                metrics["oof_roc_auc"] = float(roc_auc_score(y_train_arr, oof_proba))

            results[name] = metrics
            fitted_models[name] = model
            probabilities_by_model[name] = y_proba
            LOGGER.info(
                "%s | PR-AUC=%.4f ROC-AUC=%.4f F1=%.4f Recall=%.4f%s",
                name,
                metrics["pr_auc"],
                metrics["roc_auc"],
                metrics["f1"],
                metrics["recall"],
                f" OOF-PR-AUC={metrics['oof_pr_auc']:.4f}" if "oof_pr_auc" in metrics else "",
            )

        def _selection_key(model_name: str) -> tuple[float, float]:
            m = results[model_name]
            score = m.get("oof_pr_auc", m["pr_auc"])
            pr = score if not np.isnan(score) else -1.0
            return (pr, m["f1"])

        best_model_name = max(results, key=_selection_key)
        best_model = fitted_models[best_model_name]
        best_proba = probabilities_by_model[best_model_name]

        if best_model_name in oof_probabilities:
            recommended_threshold = find_best_f1_threshold(
                y_train_arr, oof_probabilities[best_model_name]
            )
            threshold_source = "oof_train"
        else:
            recommended_threshold = find_best_f1_threshold(y_test_arr, best_proba)
            threshold_source = "holdout_fallback"

        best_preds_tuned = (best_proba >= recommended_threshold).astype(int)
        tuned_metrics = evaluate_binary_classifier(y_test_arr, best_preds_tuned, best_proba)
        cm = confusion_matrix(y_test_arr, best_preds_tuned, labels=[0, 1]).tolist()

        save_object(self.config.model_path, best_model)
        summary: dict[str, Any] = {
            "best_model": best_model_name,
            "selection_metric": "oof_pr_auc" if can_run_cv else "pr_auc",
            "cv_folds": cv_folds,
            "best_metrics": results[best_model_name],
            "recommended_threshold": recommended_threshold,
            "threshold_source": threshold_source,
            "metrics_at_recommended_threshold": tuned_metrics,
            "confusion_matrix_at_recommended_threshold": cm,
            "all_models": results,
            "model_path": str(self.config.model_path),
        }

        if feature_names is not None:
            imp_df = extract_feature_importance(
                best_model,
                feature_names,
                X_eval=X_test,
                y_eval=y_test_arr,
                random_state=self.config.random_state,
            )
            self.config.feature_importance_path.parent.mkdir(parents=True, exist_ok=True)
            imp_df.to_csv(self.config.feature_importance_path, index=False)
            summary["feature_importance_path"] = str(self.config.feature_importance_path)

        save_json(self.config.metrics_path, summary)
        LOGGER.info(
            "Selected best model: %s (threshold=%.4f via %s, holdout F1=%.4f) -> %s",
            best_model_name,
            recommended_threshold,
            threshold_source,
            tuned_metrics["f1"],
            self.config.model_path,
        )
        return summary
