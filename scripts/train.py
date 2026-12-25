"""CLI script to build feature dataset (optional) and train/export Cross-Subject ML model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.collection.dataset_manager import DatasetManager
from backend.config import load_settings
from training.train import train_and_export


def main() -> None:
    parser = argparse.ArgumentParser(description="Train TGAM Emotion Recognition Model")
    parser.add_argument("--build-dataset", action="store_true", help="Rebuild feature CSV from raw CSVs first")
    parser.add_argument("--scaler", default="standard", choices=["standard", "robust"])
    parser.add_argument("--models", nargs="*", default=None, help="Subset of models to evaluate")
    parser.add_argument("--train-participants", nargs="*", default=None, help="Participant IDs used for training (e.g. P001)")
    parser.add_argument("--test-participants", nargs="*", default=None, help="Hold-out participant IDs for cross-subject testing (e.g. P002)")
    args = parser.parse_args()

    settings = load_settings()
    if args.build_dataset:
        dm = DatasetManager(settings)
        summary = dm.build_feature_dataset()
        print("Dataset build summary:", json.dumps(summary, indent=2))

    result = train_and_export(
        model_names=args.models,
        scaler_method=args.scaler,
        settings=settings,
        train_participants=args.train_participants,
        test_participants=args.test_participants,
    )
    print("Training & Export complete:")
    print(json.dumps(result["artifacts"], indent=2))
    print("Best model metrics:", json.dumps(result["evaluation_report"]["overall_metrics"], indent=2))


if __name__ == "__main__":
    main()
