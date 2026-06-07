"""
main.py
-------
Entry point for the MoveEasy delivery rating prediction pipeline.

Usage
-----
    python src/main.py                          # uses default config.json
    python src/main.py --config config.json     # explicit path
"""

import argparse
import logging
import sys
import os

# Allow imports from src/ regardless of working directory
sys.path.insert(0, os.path.dirname(__file__))

from parameter import load_config
from log import setup_logging, log_experiment
from connect import load_data
from preprocessing import Preprocessor
from model import ModelTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="MoveEasy ML Pipeline")
    parser.add_argument(
        "--config",
        type=str,
        default="config.json",
        help="Path to config.json (default: config.json)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------ #
    # 1. Load configuration
    # ------------------------------------------------------------------ #
    config = load_config(args.config)

    # ------------------------------------------------------------------ #
    # 2. Set up logging
    # ------------------------------------------------------------------ #
    log_cfg = config.get("logging", {})
    setup_logging(
        log_file=log_cfg.get("log_file", "ml_experiments.log"),
        level=log_cfg.get("level", "INFO"),
    )
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("MoveEasy Delivery Rating Prediction Pipeline — START")
    logger.info("=" * 60)

    # ------------------------------------------------------------------ #
    # 3. Load raw data
    # ------------------------------------------------------------------ #
    db_path = config["data"]["db_path"]
    df_feedback, df_delivery = load_data(db_path)

    # ------------------------------------------------------------------ #
    # 4. Preprocess
    # ------------------------------------------------------------------ #
    preprocessor = Preprocessor(config["preprocessing"])
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(
        df_feedback, df_delivery
    )

    # ------------------------------------------------------------------ #
    # 5. Train & evaluate models
    # ------------------------------------------------------------------ #
    trainer = ModelTrainer(config["model"])
    results_df, best_model = trainer.run(X_train, X_test, y_train, y_test)

    # ------------------------------------------------------------------ #
    # 6. Print summary table
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("MODEL COMPARISON (sorted by Test MAE ↑ = better)")
    print("=" * 70)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 70)

    best_row = results_df.iloc[0]
    print(f"\n✓ Best model : {best_row['model']}")
    print(f"  Test MAE   : {best_row['mae_test']:.4f}")
    print(f"  Test RMSE  : {best_row['rmse_test']:.4f}")
    print(f"  Test R²    : {best_row['r2_test']:.4f}")

    # ------------------------------------------------------------------ #
    # 7. Feature importance (tree-based models only)
    # ------------------------------------------------------------------ #
    imp_df = trainer.feature_importance(best_model, list(X_train.columns))
    if not imp_df.empty:
        print(f"\nTop-15 Feature Importances ({best_row['model']}):")
        print(imp_df.to_string(index=False))

    # ------------------------------------------------------------------ #
    # 8. Log experiment to file
    # ------------------------------------------------------------------ #
    log_experiment(
        hyperparameters=config["model"],
        evaluation_results={
            "best_model": best_row["model"],
            "mae_test": round(best_row["mae_test"], 4),
            "rmse_test": round(best_row["rmse_test"], 4),
            "r2_test": round(best_row["r2_test"], 4),
        },
    )

    logger.info("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
