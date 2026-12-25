"""CLI script to train iteratively until validation accuracy drops (Early Stopping)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.collection.dataset_manager import DatasetManager
from backend.config import load_settings
from training.iterative_trainer import train_until_accuracy_drops


def main() -> None:
    parser = argparse.ArgumentParser(description="Train iteratively until validation accuracy drops")
    parser.add_argument("--build-dataset", action="store_true", help="Rebuild feature CSV first")
    parser.add_argument("--algorithm", default="mlp", choices=["mlp", "gbdt", "rf"])
    parser.add_argument("--max-iterations", type=int, default=100)
    parser.add_argument("--min-iterations", type=int, default=5)
    parser.add_argument("--patience", type=int, default=2, help="Consecutive accuracy drops before stopping")
    parser.add_argument("--train-participants", nargs="*", default=None)
    parser.add_argument("--test-participants", nargs="*", default=None)
    args = parser.parse_args()

    settings = load_settings()
    if args.build_dataset:
        dm = DatasetManager(settings)
        print("Dataset build:", json.dumps(dm.build_feature_dataset(), indent=2))

    def on_step(rec):
        print(
            f"Iter {rec['iteration']:3d} | Train Acc: {rec['train_accuracy']:.4f} | "
            f"Val Acc: {rec['val_accuracy']:.4f} | Val F1: {rec['val_f1']:.4f}"
        )

    res = train_until_accuracy_drops(
        algorithm=args.algorithm,
        max_iterations=args.max_iterations,
        min_iterations=args.min_iterations,
        patience=args.patience,
        settings=settings,
        train_participants=args.train_participants,
        test_participants=args.test_participants,
        progress_cb=on_step,
    )
    print("\n=== Stopped ===")
    print("Reason:", res["stop_reason"])
    print("Best Iteration:", res["best_iteration"])
    print("Metrics:", json.dumps(res["evaluation_report"]["overall_metrics"], indent=2))


if __name__ == "__main__":
    main()
