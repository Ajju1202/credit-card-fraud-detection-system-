"""Inference pipeline CLI for scoring transactions with saved fraud artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.utils import load_object


class PredictPipeline:
    """Loads saved preprocessor and model artifacts to score new transactions."""

    def __init__(
        self,
        model_path: Path = Path("artifacts") / "model.joblib",
        preprocessor_path: Path = Path("artifacts") / "preprocessor.joblib",
    ) -> None:
        self.model_path = Path(model_path)
        self.preprocessor_path = Path(preprocessor_path)

    def predict(self, features: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
        """Return fraud probabilities and binary classifications for input rows."""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold}")
        if features.empty:
            raise ValueError("Input features DataFrame must not be empty.")

        bundle = load_object(self.preprocessor_path)
        preprocessor = bundle["preprocessor"]
        feature_columns: list[str] = bundle["feature_columns"]

        missing = [col for col in feature_columns if col not in features.columns]
        if missing:
            raise ValueError(f"Input features are missing required columns: {missing}")

        model = load_object(self.model_path)
        transformed = preprocessor.transform(features[feature_columns])
        probabilities = model.predict_proba(transformed)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        output = features.copy().reset_index(drop=True)
        output["fraud_probability"] = probabilities
        output["predicted_class"] = predictions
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
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability cutoff for fraud alerts")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {args.input_csv}")

    features = pd.read_csv(args.input_csv)
    pipeline = PredictPipeline(
        model_path=args.model_path,
        preprocessor_path=args.preprocessor_path,
    )
    scored = pipeline.predict(features, threshold=args.threshold)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(args.output_csv, index=False)
    print(f"Scored {len(scored)} rows -> {args.output_csv}")


if __name__ == "__main__":
    main()
