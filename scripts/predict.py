"""
Prediction Tool for Real Estate Market Analysis

Predict property prices for new listings using a trained model.

Usage:
    python scripts/predict.py --model outputs/models/random_forest_model.joblib \\
        --city Austin --neighborhood Downtown --sqft 2000 --bedrooms 3 --bathrooms 2 \\
        --age 10 --condition Good --has_pool 0 --has_basement 0 --has_ac 1 --has_fireplace 1 \\
        --garage_spaces 2 --lot_size 0.25 --property_type "Single Family"
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_processing import DataProcessor
from src.feature_engineering import FeatureEngineer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def build_property_df(args: argparse.Namespace) -> pd.DataFrame:
    """Build a single-row DataFrame from CLI arguments."""
    return pd.DataFrame([{
        "city": args.city,
        "neighborhood": args.neighborhood,
        "sqft": args.sqft,
        "bedrooms": args.bedrooms,
        "bathrooms": args.bathrooms,
        "age": args.age,
        "year_built": 2024 - args.age,
        "condition": args.condition,
        "has_pool": int(args.has_pool),
        "has_basement": int(args.has_basement),
        "has_ac": int(args.has_ac),
        "has_fireplace": int(args.has_fireplace),
        "garage_spaces": args.garage_spaces,
        "lot_size": args.lot_size,
        "property_type": args.property_type,
        "latitude": 30.27,   # default; could be extended
        "longitude": -97.74,
    }])


def main():
    parser = argparse.ArgumentParser(description="Predict real estate prices")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", required=True, help="Path to trained model (.joblib)")
    parser.add_argument("--city", default="Austin")
    parser.add_argument("--neighborhood", default="Downtown")
    parser.add_argument("--sqft", type=int, default=2000)
    parser.add_argument("--bedrooms", type=int, default=3)
    parser.add_argument("--bathrooms", type=float, default=2.0)
    parser.add_argument("--age", type=int, default=10)
    parser.add_argument("--condition", default="Good", choices=["Excellent", "Good", "Fair", "Poor"])
    parser.add_argument("--has_pool", type=int, default=0, choices=[0, 1])
    parser.add_argument("--has_basement", type=int, default=0, choices=[0, 1])
    parser.add_argument("--has_ac", type=int, default=1, choices=[0, 1])
    parser.add_argument("--has_fireplace", type=int, default=0, choices=[0, 1])
    parser.add_argument("--garage_spaces", type=int, default=2)
    parser.add_argument("--lot_size", type=float, default=0.25)
    parser.add_argument("--property_type", default="Single Family")
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        config = yaml.safe_load(f)

    model = joblib.load(args.model)
    logger.info(f"Loaded model from {args.model}")

    prop_df = build_property_df(args)
    engineer = FeatureEngineer(config)
    featured = engineer.run_all(prop_df, fit=True)

    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        for col in expected_features:
            if col not in featured.columns:
                featured[col] = 0
        featured = featured[expected_features]
    else:
        target = config["features"]["target_column"]
        cols = [c for c in featured.columns if c != target]
        featured = featured[cols]

    featured = featured.fillna(0)
    prediction = float(model.predict(featured)[0])

    result = {
        "predicted_price": round(prediction, 0),
        "predicted_price_formatted": f"${prediction:,.0f}",
        "price_per_sqft": round(prediction / args.sqft, 2),
        "inputs": vars(args),
    }

    print("\n" + "=" * 50)
    print("  PROPERTY PRICE PREDICTION")
    print("=" * 50)
    print(f"  Estimated Price  : ${prediction:,.0f}")
    print(f"  Price per SqFt   : ${prediction / args.sqft:,.2f}")
    print(f"  Property         : {args.bedrooms}BR/{args.bathrooms}BA, {args.sqft} sqft")
    print(f"  Location         : {args.neighborhood}, {args.city}")
    print(f"  Condition        : {args.condition}")
    print("=" * 50 + "\n")

    return result


if __name__ == "__main__":
    main()
