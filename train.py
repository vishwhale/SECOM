#!/usr/bin/env python3
"""CLI script to run the full SECOM training pipeline."""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(description="SECOM Training Pipeline")
    parser.add_argument(
        "--skip-preprocessing", action="store_true",
        help="Skip data preprocessing (use existing processed data)",
    )
    parser.add_argument(
        "--model", type=str, default=None,
        choices=["logistic_regression", "random_forest", "gradient_boosting", "xgboost"],
        help="Train only a specific model (default: all)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("  SECOM Semiconductor Defect Prediction - Training Pipeline")
    print("=" * 60)

    if not args.skip_preprocessing:
        print("\n--- Step 1: Data Preprocessing ---")
        from src.data.preprocessor import run_preprocessing_pipeline
        train_df, test_df = run_preprocessing_pipeline()
    else:
        print("\n--- Step 1: Loading Processed Data ---")
        from src.data.loader import load_processed_data
        train_df, test_df = load_processed_data()

    print("\n--- Step 2: Model Training ---")
    if args.model:
        from src.models.trainer import train_single_model, CLASSIFIERS
        from src.config import TARGET_COLUMN
        import pandas as pd

        X_train = train_df.drop(columns=[TARGET_COLUMN])
        y_train = train_df[TARGET_COLUMN].map({-1: 0, 1: 1})
        X_test = test_df.drop(columns=[TARGET_COLUMN])
        y_test = test_df[TARGET_COLUMN].map({-1: 0, 1: 1})

        model, metrics, _ = train_single_model(args.model, X_train, y_train, X_test, y_test)

        import joblib
        from src.config import MODELS_DIR
        joblib.dump(model, MODELS_DIR / "best_model.joblib")
        print(f"\nModel saved to {MODELS_DIR / 'best_model.joblib'}")
    else:
        from src.models.trainer import train_all_models
        results = train_all_models(train_df, test_df)

    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
