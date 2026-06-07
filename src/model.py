"""
model.py
--------
Model training, evaluation, and selection for the MoveEasy
delivery rating prediction pipeline.

Supports
--------
- linear_regression
- ridge
- lasso
- decision_tree
- gradient_boosting
- random_forest
"""

import logging
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Registry: map config string → (class, param_key)
# ---------------------------------------------------------------------------
MODEL_REGISTRY = {
    "linear_regression": (LinearRegression, None),
    "ridge": (Ridge, "ridge"),
    "lasso": (Lasso, "lasso"),
    "decision_tree": (DecisionTreeRegressor, "decision_tree"),
    "gradient_boosting": (GradientBoostingRegressor, "gradient_boosting"),
    "random_forest": (RandomForestRegressor, "random_forest"),
}


def _build_model(model_key: str, model_config: dict):
    """
    Instantiate a scikit-learn model from the registry using config parameters.

    Parameters
    ----------
    model_key : str
        One of the keys in MODEL_REGISTRY.
    model_config : dict
        Full model section of config.json.

    Returns
    -------
    Fitted-ready sklearn estimator.
    """
    if model_key not in MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_key}'. Choose from: {list(MODEL_REGISTRY.keys())}"
        )
    cls, param_key = MODEL_REGISTRY[model_key]
    params = model_config.get(param_key, {}) if param_key else {}
    return cls(**params)


def _evaluate(model, X_train, X_test, y_train, y_test, model_name: str) -> dict:
    """
    Compute MAE, RMSE, and R² on train and test sets.

    MAE is the primary metric because it measures average absolute error
    in rating units (1–5 scale), making it directly interpretable for
    the dispatch team.  RMSE penalises large errors more heavily, useful
    for catching systematic late-delivery spikes.  R² indicates overall
    explanatory power.

    Returns
    -------
    dict with all metrics.
    """
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    results = {
        "model": model_name,
        "mae_train": mean_absolute_error(y_train, train_pred),
        "mae_test": mean_absolute_error(y_test, test_pred),
        "rmse_train": np.sqrt(mean_squared_error(y_train, train_pred)),
        "rmse_test": np.sqrt(mean_squared_error(y_test, test_pred)),
        "r2_train": r2_score(y_train, train_pred),
        "r2_test": r2_score(y_test, test_pred),
    }

    logger.info(
        f"[{model_name}] "
        f"MAE train={results['mae_train']:.4f} test={results['mae_test']:.4f} | "
        f"RMSE train={results['rmse_train']:.4f} test={results['rmse_test']:.4f} | "
        f"R² train={results['r2_train']:.4f} test={results['r2_test']:.4f}"
    )
    return results


class ModelTrainer:
    """
    Trains and evaluates one or more regression models.

    Usage
    -----
    trainer = ModelTrainer(config["model"])
    results_df, best_model = trainer.run(X_train, X_test, y_train, y_test)
    """

    def __init__(self, model_config: dict):
        self.model_config = model_config
        self.models_to_run = model_config.get(
            "models_to_run",
            ["linear_regression", "decision_tree", "gradient_boosting", "random_forest"],
        )
        self.trained_models: dict = {}

    def run(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> tuple[pd.DataFrame, object]:
        """
        Train all configured models and return a results summary plus the best model.

        Returns
        -------
        results_df : pd.DataFrame
            One row per model with MAE, RMSE, R² on train and test.
        best_model : sklearn estimator
            The model with the lowest test MAE.
        """
        all_results = []

        for model_key in self.models_to_run:
            logger.info(f"Training model: {model_key}")
            try:
                model = _build_model(model_key, self.model_config)
                model.fit(X_train, y_train)
                self.trained_models[model_key] = model
                metrics = _evaluate(model, X_train, X_test, y_train, y_test, model_key)
                all_results.append(metrics)
            except Exception as e:
                logger.error(f"Failed to train {model_key}: {e}")

        results_df = pd.DataFrame(all_results).sort_values("mae_test")

        best_key = results_df.iloc[0]["model"]
        best_model = self.trained_models[best_key]
        logger.info(
            f"Best model: {best_key} "
            f"(test MAE = {results_df.iloc[0]['mae_test']:.4f})"
        )

        return results_df, best_model

    def feature_importance(
        self, model, feature_names: list, top_n: int = 15
    ) -> pd.DataFrame:
        """
        Return top-N feature importances for tree-based models.
        Returns an empty DataFrame for linear models.
        """
        if hasattr(model, "feature_importances_"):
            imp = pd.DataFrame(
                {"feature": feature_names,
                 "importance": model.feature_importances_}
            ).sort_values("importance", ascending=False).head(top_n)
            logger.info(f"Top feature: {imp.iloc[0]['feature']}")
            return imp
        logger.info("Model does not expose feature importances.")
        return pd.DataFrame()
