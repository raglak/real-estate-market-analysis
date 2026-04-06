"""
Data Processing Module for Real Estate Market Analysis

Handles data loading, validation, cleaning, normalization, and splitting.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)


class DataProcessor:
    """Handles all data processing tasks for real estate market analysis."""

    def __init__(self, config: Dict):
        """
        Initialize DataProcessor with configuration.

        Args:
            config: Configuration dictionary from config.yaml
        """
        self.config = config
        self.processing_config = config.get("processing", {})
        self.feature_config = config.get("features", {})
        self.label_encoders: Dict[str, LabelEncoder] = {}
        self.scaler: Optional[Union[StandardScaler, MinMaxScaler]] = None

    def load_data(self, file_path: str) -> pd.DataFrame:
        """
        Load data from CSV file with validation.

        Args:
            file_path: Path to the CSV file

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If the file does not exist
            ValueError: If the file is empty or malformed
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        logger.info(f"Loading data from {file_path}")
        df = pd.read_csv(file_path)

        if df.empty:
            raise ValueError(f"Data file is empty: {file_path}")

        logger.info(f"Loaded {len(df)} records with {len(df.columns)} columns")
        self._validate_data(df)
        return df

    def _validate_data(self, df: pd.DataFrame) -> None:
        """
        Validate data quality and log summary statistics.

        Args:
            df: Input DataFrame to validate
        """
        target = self.feature_config.get("target_column", "price")
        required_columns = [target, "sqft", "bedrooms", "bathrooms"]

        missing_cols = [c for c in required_columns if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required columns: {missing_cols}")

        missing_pct = df.isnull().mean() * 100
        high_missing = missing_pct[missing_pct > 50]
        if not high_missing.empty:
            logger.warning(f"Columns with >50% missing values:\n{high_missing}")

        if target in df.columns:
            invalid_prices = (df[target] <= 0).sum()
            if invalid_prices > 0:
                logger.warning(f"Found {invalid_prices} records with non-positive prices")

        logger.info(f"Data validation complete. Shape: {df.shape}")

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Handle missing values using appropriate strategies.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with missing values handled
        """
        df = df.copy()
        initial_missing = df.isnull().sum().sum()
        logger.info(f"Handling missing values. Total missing: {initial_missing}")

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        categorical_cols = df.select_dtypes(include=["object", "category", "string"]).columns

        for col in numeric_cols:
            if df[col].isnull().any():
                median_val = df[col].median()
                df[col] = df[col].fillna(median_val)
                logger.debug(f"Filled {col} with median: {median_val:.2f}")

        for col in categorical_cols:
            if df[col].isnull().any():
                mode_val = df[col].mode()[0] if not df[col].mode().empty else "Unknown"
                df[col] = df[col].fillna(mode_val)
                logger.debug(f"Filled {col} with mode: {mode_val}")

        remaining_missing = df.isnull().sum().sum()
        logger.info(f"Missing values handled. Remaining: {remaining_missing}")
        return df

    def detect_and_treat_outliers(
        self, df: pd.DataFrame, columns: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Detect and treat outliers using the IQR method.

        Args:
            df: Input DataFrame
            columns: List of columns to check. If None, uses all numeric columns.

        Returns:
            DataFrame with outliers treated
        """
        df = df.copy()
        method = self.processing_config.get("outlier_method", "iqr")
        threshold = self.processing_config.get("outlier_threshold", 1.5)

        if columns is None:
            target = self.feature_config.get("target_column", "price")
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            columns = [c for c in numeric_cols if c != target]

        total_outliers = 0
        for col in columns:
            if col not in df.columns:
                continue
            if method == "iqr":
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                outliers = ((df[col] < lower) | (df[col] > upper)).sum()
                if outliers > 0:
                    df[col] = df[col].clip(lower=lower, upper=upper)
                    total_outliers += outliers
                    logger.debug(f"Clipped {outliers} outliers in {col}")

        logger.info(f"Outlier treatment complete. Total outliers clipped: {total_outliers}")
        return df

    def encode_categorical(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Encode categorical columns using label encoding.

        Args:
            df: Input DataFrame
            fit: If True, fit new encoders. If False, use existing encoders.

        Returns:
            DataFrame with encoded categorical columns
        """
        df = df.copy()
        categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
        configured_cols = self.feature_config.get("categorical_columns", [])
        # Use configured list if present, otherwise fall back to all non-numeric
        if configured_cols:
            categorical_cols = [c for c in configured_cols if c in df.columns]

        for col in categorical_cols:
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    known_classes = set(le.classes_)
                    df[col] = df[col].apply(
                        lambda x: x if str(x) in known_classes else le.classes_[0]
                    )
                    df[col] = le.transform(df[col].astype(str))

        logger.info(f"Encoded {len(categorical_cols)} categorical columns")
        return df

    def scale_features(
        self, df: pd.DataFrame, feature_columns: List[str], fit: bool = True
    ) -> pd.DataFrame:
        """
        Scale numeric features.

        Args:
            df: Input DataFrame
            feature_columns: List of columns to scale
            fit: If True, fit a new scaler. If False, use existing scaler.

        Returns:
            DataFrame with scaled features
        """
        df = df.copy()
        scaling_method = self.processing_config.get("scaling_method", "standard")
        cols_to_scale = [c for c in feature_columns if c in df.columns]

        if fit:
            self.scaler = (
                StandardScaler() if scaling_method == "standard" else MinMaxScaler()
            )
            df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
        elif self.scaler is not None:
            df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])
        else:
            logger.warning("No scaler available. Skipping scaling.")

        logger.info(f"Scaled {len(cols_to_scale)} features using {scaling_method} scaler")
        return df

    def split_data(
        self, df: pd.DataFrame, target_column: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.

        Args:
            df: Input DataFrame
            target_column: Name of the target column

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        test_size = self.processing_config.get("test_size", 0.2)
        random_seed = self.processing_config.get("random_seed", 42)

        X = df.drop(columns=[target_column])
        y = df[target_column]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_seed
        )

        logger.info(
            f"Data split: train={len(X_train)}, test={len(X_test)}"
        )
        return X_train, X_test, y_train, y_test

    def clean_and_prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Full data cleaning and preparation pipeline.

        Args:
            df: Raw input DataFrame

        Returns:
            Cleaned and prepared DataFrame
        """
        logger.info("Starting full data cleaning pipeline")

        drop_cols = self.feature_config.get("drop_columns", [])
        existing_drop = [c for c in drop_cols if c in df.columns]
        if existing_drop:
            df = df.drop(columns=existing_drop)
            logger.info(f"Dropped columns: {existing_drop}")

        df = self.handle_missing_values(df)
        df = self.detect_and_treat_outliers(df)
        df = self.encode_categorical(df, fit=True)

        # Encode any remaining non-numeric columns not in categorical_columns config
        remaining_non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
        target = self.feature_config.get("target_column", "price")
        remaining_non_numeric = [c for c in remaining_non_numeric if c != target]
        for col in remaining_non_numeric:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le
            logger.debug(f"Auto-encoded remaining non-numeric column: {col}")

        logger.info(f"Data cleaning complete. Final shape: {df.shape}")
        return df

    def get_summary_statistics(self, df: pd.DataFrame) -> Dict:
        """
        Compute comprehensive summary statistics.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary of summary statistics
        """
        target = self.feature_config.get("target_column", "price")
        stats = {
            "shape": df.shape,
            "missing_values": df.isnull().sum().to_dict(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_summary": df.describe().to_dict(),
        }

        if target in df.columns:
            stats["price_stats"] = {
                "mean": float(df[target].mean()),
                "median": float(df[target].median()),
                "std": float(df[target].std()),
                "min": float(df[target].min()),
                "max": float(df[target].max()),
                "q1": float(df[target].quantile(0.25)),
                "q3": float(df[target].quantile(0.75)),
            }

        return stats


def generate_synthetic_data(config: Dict) -> pd.DataFrame:
    """
    Generate realistic synthetic real estate data.

    Args:
        config: Configuration dictionary

    Returns:
        DataFrame with synthetic real estate data
    """
    gen_config = config.get("data_generation", {})
    n_records = gen_config.get("n_records", 1200)
    seed = gen_config.get("random_seed", 42)
    cities_config = gen_config.get("cities", [])

    np.random.seed(seed)
    logger.info(f"Generating {n_records} synthetic property records")

    cities = [c["name"] for c in cities_config]
    base_prices = {c["name"]: c["base_price"] for c in cities_config}
    lat_centers = {c["name"]: c["lat_center"] for c in cities_config}
    lon_centers = {c["name"]: c["lon_center"] for c in cities_config}
    states = {c["name"]: c["state"] for c in cities_config}

    if not cities:
        cities = ["Austin", "Denver", "Nashville", "Phoenix", "Seattle"]
        base_prices = {
            "Austin": 420000, "Denver": 510000, "Nashville": 380000,
            "Phoenix": 350000, "Seattle": 650000
        }
        lat_centers = {
            "Austin": 30.27, "Denver": 39.74, "Nashville": 36.16,
            "Phoenix": 33.45, "Seattle": 47.61
        }
        lon_centers = {
            "Austin": -97.74, "Denver": -104.99, "Nashville": -86.78,
            "Phoenix": -112.07, "Seattle": -122.33
        }
        states = {
            "Austin": "TX", "Denver": "CO", "Nashville": "TN",
            "Phoenix": "AZ", "Seattle": "WA"
        }

    neighborhoods_by_city = {
        "Austin": ["Downtown", "South Congress", "East Austin", "Westlake", "Round Rock",
                   "Cedar Park", "Hyde Park", "Mueller", "Brentwood", "Tarrytown"],
        "Denver": ["Capitol Hill", "LoDo", "Cherry Creek", "Highlands", "Stapleton",
                   "Baker", "Congress Park", "Whittier", "Park Hill", "Sloan's Lake"],
        "Nashville": ["Germantown", "East Nashville", "The Gulch", "12 South", "Belmont",
                      "Green Hills", "Hillsboro Village", "Sylvan Park", "Berry Hill", "Wedgewood"],
        "Phoenix": ["Scottsdale", "Tempe", "Chandler", "Gilbert", "Mesa",
                    "Glendale", "Peoria", "Surprise", "Ahwatukee", "Arcadia"],
        "Seattle": ["Capitol Hill", "Fremont", "Ballard", "Queen Anne", "Bellevue",
                    "Kirkland", "Redmond", "Bothell", "Shoreline", "Renton"],
    }

    property_types = ["Single Family", "Townhouse", "Condo", "Multi-Family", "Ranch"]
    conditions = ["Excellent", "Good", "Fair", "Poor"]

    city_list = np.random.choice(cities, size=n_records)
    records = []

    for i, city in enumerate(city_list):
        base = base_prices[city]
        nbhd_list = neighborhoods_by_city.get(city, ["Downtown"])
        neighborhood = np.random.choice(nbhd_list)

        neighborhood_mult = np.random.uniform(0.8, 1.3)
        prop_type = np.random.choice(
            property_types, p=[0.50, 0.20, 0.15, 0.08, 0.07]
        )
        type_mult = {
            "Single Family": 1.0, "Townhouse": 0.85, "Condo": 0.70,
            "Multi-Family": 1.15, "Ranch": 0.95
        }[prop_type]

        bedrooms = int(np.clip(np.random.poisson(3.2), 1, 7))
        bathrooms = round(np.clip(np.random.normal(bedrooms * 0.7, 0.5), 1.0, bedrooms + 1), 1)
        sqft = int(np.clip(np.random.normal(bedrooms * 450 + 600, 300), 600, 6000))
        lot_size = round(np.random.uniform(0.1, 1.2) if prop_type in ["Single Family", "Ranch"] else np.random.uniform(0.05, 0.3), 3)
        age = int(np.clip(np.random.lognormal(3.2, 0.7), 0, 80))
        garage_spaces = int(np.clip(np.random.choice([0, 1, 2, 3], p=[0.1, 0.3, 0.45, 0.15]), 0, 4))
        has_pool = int(np.random.random() < (0.35 if city in ["Phoenix", "Austin"] else 0.12))
        has_basement = int(np.random.random() < (0.55 if city in ["Denver", "Nashville"] else 0.20))
        has_ac = int(np.random.random() < (0.95 if city in ["Phoenix", "Austin"] else 0.75))
        has_fireplace = int(np.random.random() < 0.40)
        condition = np.random.choice(conditions, p=[0.30, 0.45, 0.20, 0.05])
        condition_mult = {"Excellent": 1.10, "Good": 1.00, "Fair": 0.88, "Poor": 0.75}[condition]

        year_built = 2024 - age
        last_sale_year = np.random.randint(max(year_built, 2000), 2025)
        last_sale_date = f"{last_sale_year}-{np.random.randint(1,13):02d}-{np.random.randint(1,28):02d}"

        zip_prefix = {
            "Austin": "787", "Denver": "802", "Nashville": "372",
            "Phoenix": "850", "Seattle": "981"
        }.get(city, "100")
        zip_code = f"{zip_prefix}{np.random.randint(10, 99)}"

        lat = lat_centers[city] + np.random.normal(0, 0.05)
        lon = lon_centers[city] + np.random.normal(0, 0.05)

        price = (
            base
            * neighborhood_mult
            * type_mult
            * condition_mult
            * (1 + (sqft - 1800) / 10000)
            * (1 + bedrooms * 0.02)
            * (1 + has_pool * 0.08)
            * (1 + has_basement * 0.05)
            * (1 - age * 0.002)
            * (1 + garage_spaces * 0.025)
            * np.random.normal(1.0, 0.08)
        )
        price = max(50000, round(price, -3))

        records.append({
            "property_id": f"PROP{i+1:05d}",
            "address": f"{np.random.randint(100, 9999)} {np.random.choice(['Oak', 'Maple', 'Pine', 'Elm', 'Cedar', 'Birch', 'Walnut'])} {np.random.choice(['St', 'Ave', 'Blvd', 'Dr', 'Ln', 'Way'])}",
            "city": city,
            "state": states[city],
            "zip_code": zip_code,
            "neighborhood": neighborhood,
            "latitude": round(lat, 6),
            "longitude": round(lon, 6),
            "price": price,
            "sqft": sqft,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "lot_size": lot_size,
            "year_built": year_built,
            "age": age,
            "property_type": prop_type,
            "condition": condition,
            "garage_spaces": garage_spaces,
            "has_pool": has_pool,
            "has_basement": has_basement,
            "has_ac": has_ac,
            "has_fireplace": has_fireplace,
            "last_sale_date": last_sale_date,
        })

    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df)} records with {len(df.columns)} features")
    return df
