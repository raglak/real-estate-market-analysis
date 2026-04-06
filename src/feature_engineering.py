"""
Feature Engineering Module for Real Estate Market Analysis

Creates derived features to improve predictive model performance.
"""

import logging
import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Creates and transforms features for real estate price prediction."""

    def __init__(self, config: Dict):
        """
        Initialize FeatureEngineer with configuration.

        Args:
            config: Configuration dictionary from config.yaml
        """
        self.config = config
        self.feature_config = config.get("features", {})
        self.neighborhood_stats: Optional[pd.DataFrame] = None
        self.city_stats: Optional[pd.DataFrame] = None

    def create_price_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create price-related derived features.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with new price features
        """
        df = df.copy()

        if "price" in df.columns and "sqft" in df.columns:
            df["price_per_sqft"] = df["price"] / df["sqft"].replace(0, np.nan)

        if "price" in df.columns and "bedrooms" in df.columns:
            total_rooms = df.get("bedrooms", 0) + df.get("bathrooms", 0)
            df["price_per_room"] = df["price"] / total_rooms.replace(0, np.nan)

        logger.info("Created price-derived features")
        return df

    def create_location_features(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Create location-based statistical features.

        Args:
            df: Input DataFrame
            fit: If True, compute and store stats from this data.

        Returns:
            DataFrame with location-based features
        """
        df = df.copy()

        if "neighborhood" in df.columns and "price" in df.columns:
            if fit:
                self.neighborhood_stats = (
                    df.groupby("neighborhood")["price"]
                    .agg(["mean", "median", "std", "count"])
                    .rename(
                        columns={
                            "mean": "nbhd_price_mean",
                            "median": "nbhd_price_median",
                            "std": "nbhd_price_std",
                            "count": "nbhd_listing_count",
                        }
                    )
                )

            if self.neighborhood_stats is not None:
                df = df.join(self.neighborhood_stats, on="neighborhood", how="left")
                df["nbhd_price_std"] = df["nbhd_price_std"].fillna(0)

        if "city" in df.columns and "price" in df.columns:
            if fit:
                self.city_stats = (
                    df.groupby("city")["price"]
                    .agg(["mean", "median"])
                    .rename(
                        columns={"mean": "city_price_mean", "median": "city_price_median"}
                    )
                )

            if self.city_stats is not None:
                df = df.join(self.city_stats, on="city", how="left")

        if "latitude" in df.columns and "longitude" in df.columns:
            ref_lat, ref_lon = 39.5, -98.35
            df["dist_from_center"] = np.sqrt(
                (df["latitude"] - ref_lat) ** 2 + (df["longitude"] - ref_lon) ** 2
            )

        logger.info("Created location-based features")
        return df

    def create_temporal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temporal features from date columns.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with temporal features
        """
        df = df.copy()

        if "year_built" in df.columns:
            current_year = datetime.datetime.now().year
            df["property_age"] = current_year - df["year_built"]
            df["decade_built"] = (df["year_built"] // 10) * 10
            df["is_new_construction"] = (df["property_age"] <= 5).astype(int)
            df["is_vintage"] = (df["property_age"] >= 50).astype(int)

        if "last_sale_date" in df.columns:
            try:
                df["last_sale_date"] = pd.to_datetime(df["last_sale_date"])
                reference = pd.Timestamp.now().normalize()
                df["years_since_sale"] = (
                    (reference - df["last_sale_date"]).dt.days / 365.25
                ).clip(lower=0)
                df["last_sale_year"] = df["last_sale_date"].dt.year
                df["last_sale_month"] = df["last_sale_date"].dt.month
                df = df.drop(columns=["last_sale_date"])
            except Exception as exc:
                logger.warning(f"Could not parse last_sale_date: {exc}")

        logger.info("Created temporal features")
        return df

    def create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create interaction features between property attributes.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with interaction features
        """
        df = df.copy()

        if "bedrooms" in df.columns and "bathrooms" in df.columns:
            df["bed_bath_ratio"] = df["bedrooms"] / df["bathrooms"].replace(0, np.nan)
            df["total_rooms"] = df["bedrooms"] + df["bathrooms"]
            df["bed_bath_product"] = df["bedrooms"] * df["bathrooms"]

        if "sqft" in df.columns and "lot_size" in df.columns:
            df["lot_to_sqft_ratio"] = df["lot_size"] / (df["sqft"] / 43560).replace(0, np.nan)

        if "sqft" in df.columns and "bedrooms" in df.columns:
            df["sqft_per_bedroom"] = df["sqft"] / df["bedrooms"].replace(0, np.nan)

        amenity_cols = [c for c in ["has_pool", "has_basement", "has_ac", "has_fireplace"] if c in df.columns]
        if amenity_cols:
            df["total_amenities"] = df[amenity_cols].sum(axis=1)

        if "has_pool" in df.columns and "has_basement" in df.columns:
            df["pool_basement"] = df["has_pool"] * df["has_basement"]

        logger.info("Created interaction features")
        return df

    def create_quality_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create property quality index features.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with quality index features
        """
        df = df.copy()

        condition_map = {"Excellent": 4, "Good": 3, "Fair": 2, "Poor": 1}
        if "condition" in df.columns and not pd.api.types.is_numeric_dtype(df["condition"]):
            df["condition_score"] = df["condition"].astype(str).map(condition_map).fillna(2)

        quality_components = []
        if "condition_score" in df.columns:
            quality_components.append(df["condition_score"] / 4)
        if "age" in df.columns:
            quality_components.append(1 - (df["age"].clip(upper=80) / 80))
        if "total_amenities" in df.columns:
            quality_components.append(df["total_amenities"] / 4)

        if quality_components:
            df["quality_index"] = sum(quality_components) / len(quality_components)

        logger.info("Created quality index features")
        return df

    def add_polynomial_features(
        self,
        df: pd.DataFrame,
        columns: List[str],
        degree: int = 2,
        include_bias: bool = False,
    ) -> pd.DataFrame:
        """
        Add polynomial features for specified columns.

        Args:
            df: Input DataFrame
            columns: Columns to create polynomial features for
            degree: Polynomial degree
            include_bias: Whether to include bias term

        Returns:
            DataFrame with polynomial features added
        """
        df = df.copy()
        cols = [c for c in columns if c in df.columns]
        if not cols:
            return df

        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        poly_array = poly.fit_transform(df[cols])
        poly_names = poly.get_feature_names_out(cols)

        existing_cols = set(df.columns)
        new_cols = {name: poly_array[:, i] for i, name in enumerate(poly_names)
                    if name not in existing_cols}
        poly_df = pd.DataFrame(new_cols, index=df.index)
        df = pd.concat([df, poly_df], axis=1)

        logger.info(f"Added {len(new_cols)} polynomial features (degree={degree})")
        return df

    def run_all(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Run the full feature engineering pipeline.

        Args:
            df: Input DataFrame
            fit: If True, fit statistics from data (training). False for inference.

        Returns:
            DataFrame with all engineered features
        """
        logger.info("Running full feature engineering pipeline")
        df = self.create_temporal_features(df)
        df = self.create_interaction_features(df)
        df = self.create_quality_features(df)
        df = self.create_location_features(df, fit=fit)
        logger.info(f"Feature engineering complete. Shape: {df.shape}")
        return df

    def get_feature_names(self, df: pd.DataFrame) -> List[str]:
        """
        Get list of all feature column names (excluding target).

        Args:
            df: Input DataFrame

        Returns:
            List of feature column names
        """
        target = self.feature_config.get("target_column", "price")
        exclude = {"price_per_sqft", "price_per_room", target}
        return [c for c in df.columns if c not in exclude]
