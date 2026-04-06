"""
Tests for Real Estate Market Analysis Models and Core Modules
"""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

# Ensure src is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_processing import DataProcessor, generate_synthetic_data
from src.feature_engineering import FeatureEngineer
from src.models import ModelTrainer, compute_metrics
from src.analysis import MarketAnalyzer

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

CONFIG = {
    "data": {
        "raw_path": "data/raw/real_estate_data.csv",
        "processed_path": "data/processed/cleaned_data.csv",
        "analysis_path": "/tmp/test_insights.json",
    },
    "outputs": {
        "visualizations": "/tmp/test_viz",
        "reports": "/tmp/test_reports",
        "models": "/tmp/test_models",
    },
    "processing": {
        "outlier_method": "iqr",
        "outlier_threshold": 1.5,
        "test_size": 0.2,
        "validation_size": 0.1,
        "random_seed": 42,
        "scaling_method": "standard",
    },
    "features": {
        "target_column": "price",
        "categorical_columns": ["city", "neighborhood", "property_type", "condition"],
        "numeric_columns": ["sqft", "bedrooms", "bathrooms", "lot_size", "age", "garage_spaces"],
        "binary_columns": ["has_pool", "has_basement", "has_ac", "has_fireplace"],
        "drop_columns": ["property_id", "address", "zip_code", "last_sale_date"],
    },
    "models": {
        "random_state": 42,
        "cv_folds": 3,
        "linear_regression": {"fit_intercept": True},
        "random_forest": {
            "n_estimators": 50,
            "max_depth": 5,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "n_jobs": 1,
        },
        "xgboost": {
            "n_estimators": 50,
            "max_depth": 4,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "n_jobs": 1,
        },
        "lightgbm": {
            "n_estimators": 50,
            "max_depth": 4,
            "learning_rate": 0.1,
            "num_leaves": 15,
            "n_jobs": 1,
        },
    },
    "data_generation": {
        "n_records": 200,
        "random_seed": 42,
        "cities": [
            {"name": "Austin", "state": "TX", "base_price": 420000, "lat_center": 30.27, "lon_center": -97.74},
            {"name": "Denver", "state": "CO", "base_price": 510000, "lat_center": 39.74, "lon_center": -104.99},
        ],
    },
    "visualization": {
        "figure_size": [10, 6],
        "dpi": 72,
        "style": "ggplot",
        "save_format": "png",
    },
    "logging": {"level": "ERROR"},
}


@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small synthetic dataset for testing."""
    np.random.seed(42)
    n = 150
    return pd.DataFrame({
        "property_id": [f"P{i}" for i in range(n)],
        "address": ["123 Main St"] * n,
        "city": np.random.choice(["Austin", "Denver"], n),
        "state": np.random.choice(["TX", "CO"], n),
        "zip_code": np.random.choice(["78701", "80202"], n),
        "neighborhood": np.random.choice(["Downtown", "Midtown", "Suburbs"], n),
        "latitude": np.random.uniform(30.0, 40.0, n),
        "longitude": np.random.uniform(-105.0, -97.0, n),
        "price": np.random.uniform(200_000, 800_000, n),
        "sqft": np.random.randint(800, 4000, n),
        "bedrooms": np.random.randint(1, 6, n),
        "bathrooms": np.random.choice([1.0, 1.5, 2.0, 2.5, 3.0], n),
        "lot_size": np.random.uniform(0.1, 1.0, n),
        "year_built": np.random.randint(1960, 2023, n),
        "age": np.random.randint(1, 60, n),
        "property_type": np.random.choice(["Single Family", "Condo", "Townhouse"], n),
        "condition": np.random.choice(["Excellent", "Good", "Fair", "Poor"], n),
        "garage_spaces": np.random.randint(0, 4, n),
        "has_pool": np.random.randint(0, 2, n),
        "has_basement": np.random.randint(0, 2, n),
        "has_ac": np.random.randint(0, 2, n),
        "has_fireplace": np.random.randint(0, 2, n),
        "last_sale_date": "2020-06-15",
    })


# ---------------------------------------------------------------------------
# Data Generation Tests
# ---------------------------------------------------------------------------

class TestDataGeneration:
    def test_generate_returns_dataframe(self):
        df = generate_synthetic_data(CONFIG)
        assert isinstance(df, pd.DataFrame)

    def test_generate_correct_record_count(self):
        df = generate_synthetic_data(CONFIG)
        assert len(df) == CONFIG["data_generation"]["n_records"]

    def test_generate_has_required_columns(self):
        df = generate_synthetic_data(CONFIG)
        required = ["price", "sqft", "bedrooms", "bathrooms", "city", "neighborhood"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_generate_positive_prices(self):
        df = generate_synthetic_data(CONFIG)
        assert (df["price"] > 0).all()

    def test_generate_valid_bedrooms(self):
        df = generate_synthetic_data(CONFIG)
        assert df["bedrooms"].between(1, 10).all()

    def test_generate_valid_sqft(self):
        df = generate_synthetic_data(CONFIG)
        assert (df["sqft"] > 0).all()


# ---------------------------------------------------------------------------
# DataProcessor Tests
# ---------------------------------------------------------------------------

class TestDataProcessor:
    def setup_method(self):
        self.processor = DataProcessor(CONFIG)

    def test_validate_missing_columns_raises(self):
        df = pd.DataFrame({"sqft": [100], "bedrooms": [2]})
        with pytest.raises(ValueError, match="Missing required columns"):
            self.processor._validate_data(df)

    def test_handle_missing_values_numeric(self, sample_df):
        df = sample_df.copy()
        df.loc[0, "sqft"] = np.nan
        df_clean = self.processor.handle_missing_values(df)
        assert df_clean["sqft"].isnull().sum() == 0

    def test_handle_missing_values_categorical(self, sample_df):
        df = sample_df.copy()
        df.loc[0, "city"] = np.nan
        df_clean = self.processor.handle_missing_values(df)
        assert df_clean["city"].isnull().sum() == 0

    def test_detect_and_treat_outliers(self, sample_df):
        df = sample_df.copy()
        df.loc[0, "sqft"] = 999_999
        df_treated = self.processor.detect_and_treat_outliers(df, columns=["sqft"])
        assert df_treated.loc[0, "sqft"] < 999_999

    def test_encode_categorical(self, sample_df):
        df_clean = self.processor.handle_missing_values(sample_df)
        df_enc = self.processor.encode_categorical(df_clean, fit=True)
        assert df_enc["city"].dtype in [np.int64, np.int32, int]

    def test_split_data_sizes(self, sample_df):
        df = sample_df.drop(columns=["property_id", "address", "zip_code", "last_sale_date"])
        df = self.processor.handle_missing_values(df)
        X_train, X_test, y_train, y_test = self.processor.split_data(df, "price")
        total = len(X_train) + len(X_test)
        assert total == len(df)
        assert len(X_test) / total == pytest.approx(0.2, abs=0.05)

    def test_clean_and_prepare_drops_columns(self, sample_df):
        df_clean = self.processor.clean_and_prepare(sample_df)
        for col in ["property_id", "address", "zip_code"]:
            assert col not in df_clean.columns

    def test_get_summary_statistics(self, sample_df):
        stats = self.processor.get_summary_statistics(sample_df)
        assert "price_stats" in stats
        assert "mean" in stats["price_stats"]
        assert stats["price_stats"]["mean"] > 0


# ---------------------------------------------------------------------------
# FeatureEngineer Tests
# ---------------------------------------------------------------------------

class TestFeatureEngineer:
    def setup_method(self):
        self.engineer = FeatureEngineer(CONFIG)

    def test_create_interaction_features(self, sample_df):
        df = self.engineer.create_interaction_features(sample_df)
        assert "total_rooms" in df.columns
        assert "bed_bath_ratio" in df.columns
        assert "total_amenities" in df.columns

    def test_create_temporal_features(self, sample_df):
        df = self.engineer.create_temporal_features(sample_df)
        assert "property_age" in df.columns
        assert "decade_built" in df.columns
        assert "is_new_construction" in df.columns

    def test_create_location_features(self, sample_df):
        df = self.engineer.create_location_features(sample_df, fit=True)
        assert "nbhd_price_mean" in df.columns
        assert "city_price_mean" in df.columns

    def test_create_quality_features(self, sample_df):
        df = self.engineer.create_interaction_features(sample_df)
        df = self.engineer.create_quality_features(df)
        assert "condition_score" in df.columns
        assert "quality_index" in df.columns

    def test_run_all_increases_features(self, sample_df):
        n_cols_before = len(sample_df.columns)
        df = self.engineer.run_all(sample_df, fit=True)
        assert len(df.columns) > n_cols_before

    def test_get_feature_names_excludes_target(self, sample_df):
        df = self.engineer.run_all(sample_df, fit=True)
        feature_names = self.engineer.get_feature_names(df)
        assert "price" not in feature_names


# ---------------------------------------------------------------------------
# compute_metrics Tests
# ---------------------------------------------------------------------------

class TestComputeMetrics:
    def test_perfect_predictions(self):
        y = np.array([100_000, 200_000, 300_000], dtype=float)
        metrics = compute_metrics(y, y)
        assert metrics["r2"] == pytest.approx(1.0)
        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["mae"] == pytest.approx(0.0)

    def test_metrics_keys(self):
        y_true = np.array([100_000, 200_000, 300_000], dtype=float)
        y_pred = np.array([110_000, 190_000, 310_000], dtype=float)
        metrics = compute_metrics(y_true, y_pred)
        assert set(metrics.keys()) == {"r2", "rmse", "mae", "mape"}

    def test_r2_below_one_for_imperfect(self):
        y_true = np.array([100_000, 200_000, 300_000, 400_000], dtype=float)
        y_pred = np.array([120_000, 180_000, 320_000, 380_000], dtype=float)
        metrics = compute_metrics(y_true, y_pred)
        assert metrics["r2"] < 1.0
        assert metrics["rmse"] > 0


# ---------------------------------------------------------------------------
# ModelTrainer Tests
# ---------------------------------------------------------------------------

class TestModelTrainer:
    def setup_method(self):
        self.trainer = ModelTrainer(CONFIG)

    def _get_train_test(self, sample_df):
        processor = DataProcessor(CONFIG)
        df = processor.clean_and_prepare(sample_df)
        engineer = FeatureEngineer(CONFIG)
        df = engineer.run_all(df, fit=True)
        df = df.fillna(0)
        X_train, X_test, y_train, y_test = processor.split_data(df, "price")
        return X_train, X_test, y_train, y_test

    def test_train_linear_regression(self, sample_df):
        X_train, X_test, y_train, y_test = self._get_train_test(sample_df)
        model = self.trainer._build_linear_regression()
        metrics = self.trainer.train_model("Linear Regression", model, X_train, y_train, X_test, y_test)
        assert "r2" in metrics
        assert metrics["r2"] > -10  # sanity check

    def test_train_random_forest(self, sample_df):
        X_train, X_test, y_train, y_test = self._get_train_test(sample_df)
        model = self.trainer._build_random_forest()
        metrics = self.trainer.train_model("Random Forest", model, X_train, y_train, X_test, y_test)
        assert metrics["rmse"] > 0
        assert metrics["mae"] > 0

    def test_train_all_models(self, sample_df):
        X_train, X_test, y_train, y_test = self._get_train_test(sample_df)
        all_metrics = self.trainer.train_all_models(X_train, y_train, X_test, y_test, run_cv=False)
        assert "Linear Regression" in all_metrics
        assert "Random Forest" in all_metrics

    def test_get_best_model(self, sample_df):
        X_train, X_test, y_train, y_test = self._get_train_test(sample_df)
        self.trainer.train_all_models(X_train, y_train, X_test, y_test, run_cv=False)
        best_name, best_model = self.trainer.get_best_model()
        assert best_name in self.trainer.models
        assert hasattr(best_model, "predict")

    def test_predict_returns_array(self, sample_df):
        X_train, X_test, y_train, y_test = self._get_train_test(sample_df)
        self.trainer.train_all_models(X_train, y_train, X_test, y_test, run_cv=False)
        preds = self.trainer.predict("Linear Regression", X_test)
        assert len(preds) == len(X_test)
        assert isinstance(preds, np.ndarray)

    def test_predict_unknown_model_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self.trainer.predict("NonExistent", pd.DataFrame())

    def test_get_metrics_summary_dataframe(self, sample_df):
        X_train, X_test, y_train, y_test = self._get_train_test(sample_df)
        self.trainer.train_all_models(X_train, y_train, X_test, y_test, run_cv=False)
        summary = self.trainer.get_metrics_summary()
        assert isinstance(summary, pd.DataFrame)
        assert "r2" in summary.columns


# ---------------------------------------------------------------------------
# MarketAnalyzer Tests
# ---------------------------------------------------------------------------

class TestMarketAnalyzer:
    def setup_method(self):
        self.analyzer = MarketAnalyzer(CONFIG)

    def test_segment_analysis_returns_df(self, sample_df):
        result = self.analyzer.segment_analysis(sample_df)
        assert isinstance(result, pd.DataFrame)
        assert "market_segment" in result.columns
        assert len(result) == 4  # Budget, Mid-Range, Upper-Mid, Luxury

    def test_identify_investment_opportunities(self, sample_df):
        opps = self.analyzer.identify_investment_opportunities(sample_df, top_n=10)
        assert isinstance(opps, pd.DataFrame)
        assert len(opps) <= 10
        assert "investment_score" in opps.columns

    def test_neighborhood_ranking(self, sample_df):
        ranking = self.analyzer.neighborhood_ranking(sample_df)
        assert isinstance(ranking, pd.DataFrame)
        assert "neighborhood" in ranking.columns
        assert "rank" in ranking.columns

    def test_risk_assessment_keys(self, sample_df):
        risk = self.analyzer.risk_assessment(sample_df)
        assert "price_volatility" in risk
        assert "outlier_risk" in risk

    def test_market_projections(self, sample_df):
        proj = self.analyzer.market_projections(sample_df)
        assert isinstance(proj, dict)

    def test_generate_insights_creates_file(self, sample_df, tmp_path):
        config = dict(CONFIG)
        config["data"] = dict(CONFIG["data"])
        config["data"]["analysis_path"] = str(tmp_path / "insights.json")
        config["outputs"] = dict(CONFIG["outputs"])
        config["outputs"]["reports"] = str(tmp_path / "reports")
        analyzer = MarketAnalyzer(config)
        insights = analyzer.generate_insights(sample_df)
        assert Path(config["data"]["analysis_path"]).exists()
        assert "dataset_overview" in insights
