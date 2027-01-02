"""Shared serialization and evaluation utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def save_object(file_path: Path, obj: Any) -> Path:
    """Persist a Python object with joblib, creating parent directories if needed."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    return path


def load_object(file_path: Path) -> Any:
    """Load a joblib-serialized object, raising FileNotFoundError if missing."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Serialized artifact not found: {path}")
    return joblib.load(path)


def save_json(file_path: Path, payload: dict[str, Any]) -> Path:
    """Write a JSON document with readable indentation."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def evaluate_binary_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> dict[str, float]:
    """Compute binary fraud detection metrics including PR-AUC and ROC-AUC."""
    y_arr = np.asarray(y_true)
    has_both_classes = len(np.unique(y_arr)) == 2

    return {
        "accuracy": float(accuracy_score(y_arr, y_pred)),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "alert_rate": float(np.mean(y_pred)),
        "roc_auc": float(roc_auc_score(y_arr, y_proba)) if has_both_classes else float("nan"),
        "pr_auc": (
            float(average_precision_score(y_arr, y_proba)) if has_both_classes else float("nan")
        ),
    }
