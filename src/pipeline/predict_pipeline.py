"""Inference pipeline CLI for scoring transactions with saved fraud artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils import load_object


class PredictPipeline:
    """Loads saved preprocessor and model artifacts once and scores new transactions."""

    def __init__(
        self,
        model_path: Path = Path("artifacts") / "model.joblib",
        preprocessor_path: Path = Path("artifacts") / "preprocessor.joblib",
        metrics_path: Path | None = Path("artifacts") / "metrics.json",
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)
        self.metrics_path = Path(metrics_path) if metrics_path is not None else None
        self._model: Any | None = None
        self._preprocessor_bundle: dict[str, Any] | None = None

    def _load_artifacts(self) -> tuple[Any, dict[str, Any]]:
        if self._preprocessor_bundle is None:
            self._preprocessor_bundle = load_object(self.preprocessor_path)
        if self._model is None:
            self._model = load_object(self.model_path)
        return self._model, self._preprocessor_bundle

    def resolve_threshold(self, threshold: float | None = 0.5) -> float:
        """Resolve an explicit threshold or load recommended_threshold from metrics.json."""
        if threshold is None:
            if self.metrics_path is not None and self.metrics_path.is_file():
                try:
                    payload = json.loads(self.metrics_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Failed to parse metrics JSON at '{self.metrics_path}': {exc}"
                    ) from exc
                recommended = payload.get("recommended_threshold")
                if isinstance(recommended, (int, float)) and 0.0 <= float(recommended) <= 1.0:
                    return float(recommended)
            return 0.5

        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")
        return float(threshold)

    def predict(
        self,
        features: pd.DataFrame,
        threshold: float | None = 0.5,
        sort_by_risk: bool = False,
    ) -> pd.DataFrame:
        """Return fraud probabilities, binary classifications, and threshold used."""
        if features.empty:
            raise ValueError("Input features DataFrame must not be empty.")

        active_threshold = self.resolve_threshold(threshold)
        model, bundle = self._load_artifacts()
        preprocessor = bundle["preprocessor"]
        feature_columns: list[str] = bundle["feature_columns"]

        missing = [col for col in feature_columns if col not in features.columns]
        if missing:
            raise ValueError(f"Input features are missing required columns: {missing}")

        transformed = preprocessor.transform(features[feature_columns])
        probabilities = model.predict_proba(transformed)[:, 1]
        predictions = (probabilities >= active_threshold).astype(int)

        output = features.copy().reset_index(drop=True)
        output["fraud_probability"] = probabilities
        output["predicted_class"] = predictions
        output["threshold_used"] = active_threshold
        if sort_by_risk:
            output = output.sort_values("fraud_probability", ascending=False).reset_index(drop=True)
        return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score credit card transactions using trained pipeline artifacts."
    )
    parser.add_argument("--input-csv", type=Path, required=True, help="CSV of transactions to score")
    parser.add_argument("--output-csv", type=Path, default=Path("artifacts") / "predictions.csv", help="Output CSV path")
    parser.add_argument("--model-path", type=Path, default=Path("artifacts") / "model.joblib", help="Saved model artifact")
    parser.add_argument(
        "--preprocessor-path",
        type=Path,
        default=Path("artifacts") / "preprocessor.joblib",
        help="Saved preprocessor artifact",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=Path("artifacts") / "metrics.json",
        help="Saved metrics.json containing recommended_threshold",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability cutoff for fraud alerts")
    parser.add_argument(
        "--use-recommended-threshold",
        action="store_true",
        help="Use recommended_threshold from metrics.json instead of --threshold",
    )
    parser.add_argument(
        "--sort-by-risk",
        action="store_true",
        help="Sort output rows descending by fraud_probability for analyst triage",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    features = pd.read_csv(args.input_csv)
    pipeline = PredictPipeline(
        model_path=args.model_path,
        preprocessor_path=args.preprocessor_path,
        metrics_path=args.metrics_path,
    )
    threshold = None if args.use_recommended_threshold else args.threshold
    scored = pipeline.predict(features, threshold=threshold, sort_by_risk=args.sort_by_risk)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output_csv, index=False)
    print(f"Scored {len(scored)} rows -> {args.output_csv} (threshold={scored['threshold_used'].iloc[0]:.4f})")


if __name__ == "__main__":
    main()
