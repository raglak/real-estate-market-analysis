"""
Predictive Models Module for Real Estate Market Analysis

Implements multiple regression models with evaluation, cross-validation,
and hyperparameter tuning.
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_score

logger = logging.getLogger(__name__)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute regression metrics.

    Args:
        y_true: Actual target values
        y_pred: Predicted target values

    Returns:
        Dictionary with r2, rmse, mae, mape
    """
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, np.nan, y_true))) * 100
    return {"r2": r2, "rmse": rmse, "mae": mae, "mape": float(np.nan_to_num(mape))}


class ModelTrainer:
    """Trains and evaluates real estate price prediction models."""

    def __init__(self, config: Dict):
        """
        Initialize ModelTrainer with configuration.

        Args:
            config: Configuration dictionary from config.yaml
        """
        self.config = config
        self.model_config = config.get("models", {})
        self.output_dir = Path(config.get("outputs", {}).get("models", "outputs/models"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.random_state = self.model_config.get("random_state", 42)
        self.cv_folds = self.model_config.get("cv_folds", 5)

        self.models: Dict[str, Any] = {}
        self.metrics: Dict[str, Dict] = {}
        self.cv_scores: Dict[str, np.ndarray] = {}
        self.feature_importances: Dict[str, np.ndarray] = {}

    def _build_linear_regression(self) -> LinearRegression:
        cfg = self.model_config.get("linear_regression", {})
        return LinearRegression(fit_intercept=cfg.get("fit_intercept", True))

    def _build_random_forest(self) -> RandomForestRegressor:
        cfg = self.model_config.get("random_forest", {})
        return RandomForestRegressor(
            n_estimators=cfg.get("n_estimators", 200),
            max_depth=cfg.get("max_depth", 15),
            min_samples_split=cfg.get("min_samples_split", 5),
            min_samples_leaf=cfg.get("min_samples_leaf", 2),
            random_state=self.random_state,
            n_jobs=cfg.get("n_jobs", -1),
        )

    def _build_xgboost(self):
        try:
            from xgboost import XGBRegressor
        except ImportError:
            logger.warning("XGBoost not installed. Skipping.")
            return None
        cfg = self.model_config.get("xgboost", {})
        return XGBRegressor(
            n_estimators=cfg.get("n_estimators", 300),
            max_depth=cfg.get("max_depth", 6),
            learning_rate=cfg.get("learning_rate", 0.05),
            subsample=cfg.get("subsample", 0.8),
            colsample_bytree=cfg.get("colsample_bytree", 0.8),
            random_state=self.random_state,
            n_jobs=cfg.get("n_jobs", -1),
            verbosity=0,
        )

    def _build_lightgbm(self):
        try:
            from lightgbm import LGBMRegressor
        except ImportError:
            logger.warning("LightGBM not installed. Skipping.")
            return None
        cfg = self.model_config.get("lightgbm", {})
        return LGBMRegressor(
            n_estimators=cfg.get("n_estimators", 300),
            max_depth=cfg.get("max_depth", 6),
            learning_rate=cfg.get("learning_rate", 0.05),
            num_leaves=cfg.get("num_leaves", 31),
            random_state=self.random_state,
            n_jobs=cfg.get("n_jobs", -1),
            verbose=-1,
        )

    def _build_ridge(self) -> Ridge:
        return Ridge(alpha=1.0, random_state=self.random_state)

    def train_model(
        self,
        name: str,
        model: Any,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
    ) -> Dict[str, float]:
        """
        Train a single model and compute test metrics.

        Args:
            name: Model display name
            model: Scikit-learn compatible model instance
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets

        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test.values, y_pred)

        self.models[name] = model
        self.metrics[name] = metrics

        if hasattr(model, "feature_importances_"):
            self.feature_importances[name] = model.feature_importances_
        elif hasattr(model, "coef_"):
            self.feature_importances[name] = np.abs(model.coef_)

        logger.info(
            f"{name} - R²: {metrics['r2']:.4f}, RMSE: ${metrics['rmse']:,.0f}, MAE: ${metrics['mae']:,.0f}"
        )
        return metrics

    def cross_validate(
        self, name: str, model: Any, X: pd.DataFrame, y: pd.Series
    ) -> np.ndarray:
        """
        Perform k-fold cross-validation.

        Args:
            name: Model name for logging
            model: Model to cross-validate
            X: Feature matrix
            y: Target vector

        Returns:
            Array of CV R² scores
        """
        kf = KFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        scores = cross_val_score(model, X, y, cv=kf, scoring="r2", n_jobs=-1)
        self.cv_scores[name] = scores
        logger.info(
            f"{name} CV R²: {scores.mean():.4f} ± {scores.std():.4f}"
        )
        return scores

    def train_all_models(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
        y_test: pd.Series,
        run_cv: bool = False,
    ) -> Dict[str, Dict]:
        """
        Train all configured models.

        Args:
            X_train: Training features
            y_train: Training targets
            X_test: Test features
            y_test: Test targets
            run_cv: Whether to run cross-validation

        Returns:
            Dictionary of model_name -> metrics
        """
        builders = {
            "Linear Regression": self._build_linear_regression,
            "Ridge Regression": self._build_ridge,
            "Random Forest": self._build_random_forest,
            "XGBoost": self._build_xgboost,
            "LightGBM": self._build_lightgbm,
        }

        X_all = pd.concat([X_train, X_test])
        y_all = pd.concat([y_train, y_test])

        for name, builder in builders.items():
            model = builder()
            if model is None:
                continue
            self.train_model(name, model, X_train, y_train, X_test, y_test)
            if run_cv:
                self.cross_validate(name, builder(), X_all, y_all)

        return self.metrics

    def get_best_model(self) -> Tuple[str, Any]:
        """
        Get the best model based on R² score on test data.

        Returns:
            Tuple of (model_name, model_object)
        """
        if not self.metrics:
            raise ValueError("No models have been trained yet")
        best_name = max(self.metrics, key=lambda k: self.metrics[k]["r2"])
        return best_name, self.models[best_name]

    def save_model(self, name: str, filename: Optional[str] = None) -> str:
        """
        Save a trained model to disk using joblib.

        Args:
            name: Name of the model to save
            filename: Optional custom filename

        Returns:
            Path to saved model file
        """
        if name not in self.models:
            raise ValueError(f"Model '{name}' not found")
        safe_name = name.lower().replace(" ", "_")
        fname = filename or f"{safe_name}_model.joblib"
        path = self.output_dir / fname
        joblib.dump(self.models[name], path)
        logger.info(f"Saved model '{name}' to {path}")
        return str(path)

    def save_all_models(self) -> Dict[str, str]:
        """
        Save all trained models to disk.

        Returns:
            Dictionary of model_name -> saved path
        """
        paths = {}
        for name in self.models:
            paths[name] = self.save_model(name)
        return paths

    def load_model(self, path: str) -> Any:
        """
        Load a saved model from disk.

        Args:
            path: Path to model file

        Returns:
            Loaded model object
        """
        model = joblib.load(path)
        logger.info(f"Loaded model from {path}")
        return model

    def predict(self, model_name: str, X: pd.DataFrame) -> np.ndarray:
        """
        Make predictions using a trained model.

        Args:
            model_name: Name of the model to use
            X: Feature matrix

        Returns:
            Array of predicted prices
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Train it first.")
        return self.models[model_name].predict(X)

    def get_metrics_summary(self) -> pd.DataFrame:
        """
        Get a summary DataFrame of all model metrics.

        Returns:
            DataFrame with metrics for each model
        """
        if not self.metrics:
            return pd.DataFrame()
        rows = []
        for name, m in self.metrics.items():
            row = {"model": name, **m}
            if name in self.cv_scores:
                row["cv_r2_mean"] = self.cv_scores[name].mean()
                row["cv_r2_std"] = self.cv_scores[name].std()
            rows.append(row)
        df = pd.DataFrame(rows).set_index("model")
        return df.sort_values("r2", ascending=False)

    def get_feature_importance_df(
        self, model_name: str, feature_names: List[str]
    ) -> pd.DataFrame:
        """
        Get feature importance as a sorted DataFrame.

        Args:
            model_name: Name of the model
            feature_names: List of feature names

        Returns:
            DataFrame with feature and importance columns
        """
        if model_name not in self.feature_importances:
            raise ValueError(f"No feature importances for model '{model_name}'")
        importances = self.feature_importances[model_name]
        df = pd.DataFrame(
            {"feature": feature_names[:len(importances)], "importance": importances}
        ).sort_values("importance", ascending=False)
        return df
