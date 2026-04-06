"""
End-to-End Training Pipeline for Real Estate Market Analysis

Usage:
    python scripts/train_pipeline.py [--config config.yaml] [--no-cv]
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
import yaml

# Ensure src/ is importable
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data_processing import DataProcessor, generate_synthetic_data
from src.feature_engineering import FeatureEngineer
from src.models import ModelTrainer
from src.visualization import Visualizer
from src.analysis import MarketAnalyzer


def setup_logging(config: dict) -> None:
    log_config = config.get("logging", {})
    logging.basicConfig(
        level=getattr(logging, log_config.get("level", "INFO")),
        format=log_config.get("format", "%(asctime)s - %(levelname)s - %(message)s"),
        handlers=[logging.StreamHandler()],
    )


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Real Estate Market Analysis Training Pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--no-cv", action="store_true", help="Skip cross-validation")
    args = parser.parse_args()

    config = load_config(args.config)
    setup_logging(config)
    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info("  Real Estate Market Analysis — Training Pipeline")
    logger.info("=" * 60)

    # --- Step 1: Load or generate data ---
    raw_path = ROOT / config["data"]["raw_path"]
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    if raw_path.exists():
        logger.info(f"Loading existing dataset from {raw_path}")
        raw_df = pd.read_csv(raw_path)
    else:
        logger.info("Generating synthetic dataset...")
        raw_df = generate_synthetic_data(config)
        raw_df.to_csv(raw_path, index=False)
        logger.info(f"Saved dataset to {raw_path} ({len(raw_df)} records)")

    # --- Step 2: Data processing ---
    processor = DataProcessor(config)
    cleaned_df = processor.clean_and_prepare(raw_df)

    processed_path = ROOT / config["data"]["processed_path"]
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(processed_path, index=False)
    logger.info(f"Saved cleaned data to {processed_path}")

    # --- Step 3: Feature engineering ---
    engineer = FeatureEngineer(config)
    featured_df = engineer.run_all(cleaned_df, fit=True)

    target = config["features"]["target_column"]
    feature_cols = [c for c in featured_df.columns if c != target]
    featured_df = featured_df.dropna(subset=feature_cols + [target])

    # --- Step 4: Visualize raw data ---
    visualizer = Visualizer(config)
    logger.info("Generating EDA visualizations...")
    visualizer.plot_price_distribution(raw_df)
    visualizer.plot_correlation_heatmap(featured_df)
    visualizer.plot_price_by_city(raw_df)
    visualizer.plot_scatter_price_sqft(raw_df)
    visualizer.plot_price_trends(raw_df)
    visualizer.plot_neighborhood_analysis(raw_df)
    visualizer.plot_amenity_impact(raw_df)

    # --- Step 5: Train-test split ---
    X_train, X_test, y_train, y_test = processor.split_data(featured_df, target)
    feature_names = list(X_train.columns)
    logger.info(f"Train: {len(X_train)}, Test: {len(X_test)}, Features: {len(feature_names)}")

    # --- Step 6: Train models ---
    trainer = ModelTrainer(config)
    all_metrics = trainer.train_all_models(
        X_train, y_train, X_test, y_test, run_cv=not args.no_cv
    )

    # --- Step 7: Print metrics summary ---
    metrics_df = trainer.get_metrics_summary()
    logger.info("\n" + metrics_df.to_string())

    # --- Step 8: Model visualizations ---
    best_name, best_model = trainer.get_best_model()
    logger.info(f"\nBest model: {best_name} (R²={all_metrics[best_name]['r2']:.4f})")

    y_pred = trainer.predict(best_name, X_test)
    visualizer.plot_actual_vs_predicted(y_test.values, y_pred, best_name)
    visualizer.plot_model_comparison(all_metrics)

    if best_name in trainer.feature_importances:
        importances = trainer.feature_importances[best_name]
        visualizer.plot_feature_importance(feature_names, importances, best_name)

    # --- Step 9: Save models ---
    saved_paths = trainer.save_all_models()
    for name, path in saved_paths.items():
        logger.info(f"Saved: {name} -> {path}")

    # --- Step 10: Business analysis ---
    analyzer = MarketAnalyzer(config)
    insights = analyzer.generate_insights(raw_df, all_metrics, best_name)
    top_opportunities = analyzer.identify_investment_opportunities(raw_df)
    logger.info(f"\nTop investment opportunity: {top_opportunities.iloc[0].to_dict() if len(top_opportunities) else 'None'}")
    analyzer.print_summary(insights)

    logger.info("Training pipeline complete!")


if __name__ == "__main__":
    main()
