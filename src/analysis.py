"""
Business Analysis Module for Real Estate Market Analysis

Performs market segment analysis, investment identification,
risk assessment, and growth projections.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class MarketAnalyzer:
    """Performs business intelligence and market analysis."""

    def __init__(self, config: Dict):
        """
        Initialize MarketAnalyzer with configuration.

        Args:
            config: Configuration dictionary from config.yaml
        """
        self.config = config
        self.output_dir = Path(config.get("outputs", {}).get("reports", "outputs/reports"))
        self.analysis_path = Path(config.get("data", {}).get("analysis_path", "data/analysis/insights.json"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.analysis_path.parent.mkdir(parents=True, exist_ok=True)

    def segment_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze the market by price segments.

        Args:
            df: Input DataFrame with price column

        Returns:
            DataFrame with segment statistics
        """
        df = df.copy()
        quantiles = df["price"].quantile([0.25, 0.50, 0.75])
        conditions = [
            df["price"] <= quantiles[0.25],
            (df["price"] > quantiles[0.25]) & (df["price"] <= quantiles[0.50]),
            (df["price"] > quantiles[0.50]) & (df["price"] <= quantiles[0.75]),
            df["price"] > quantiles[0.75],
        ]
        labels = ["Budget", "Mid-Range", "Upper-Mid", "Luxury"]
        df["market_segment"] = np.select(conditions, labels, default="Mid-Range")

        segment_stats = (
            df.groupby("market_segment")
            .agg(
                count=("price", "count"),
                mean_price=("price", "mean"),
                median_price=("price", "median"),
                mean_sqft=("sqft", "mean"),
                mean_bedrooms=("bedrooms", "mean"),
            )
            .reindex(labels)
            .reset_index()
        )
        segment_stats["price_range_min"] = [0, quantiles[0.25], quantiles[0.50], quantiles[0.75]]
        segment_stats["price_range_max"] = [quantiles[0.25], quantiles[0.50], quantiles[0.75], df["price"].max()]
        logger.info("Market segment analysis complete")
        return segment_stats

    def identify_investment_opportunities(
        self, df: pd.DataFrame, top_n: int = 20
    ) -> pd.DataFrame:
        """
        Identify properties with high investment potential.

        Investment score is based on price-per-sqft relative to neighborhood median,
        property age, condition, and amenities.

        Args:
            df: Input DataFrame
            top_n: Number of top opportunities to return

        Returns:
            DataFrame of top investment properties
        """
        df = df.copy()

        if "price" in df.columns and "sqft" in df.columns:
            df["price_per_sqft"] = df["price"] / df["sqft"].replace(0, np.nan)

        if "neighborhood" in df.columns and "price_per_sqft" in df.columns:
            nbhd_median_ppsf = df.groupby("neighborhood")["price_per_sqft"].transform("median")
            df["relative_value"] = nbhd_median_ppsf / df["price_per_sqft"].replace(0, np.nan)
        else:
            df["relative_value"] = 1.0

        condition_score = {"Excellent": 0.9, "Good": 1.0, "Fair": 1.2, "Poor": 1.4}
        if "condition" in df.columns and df["condition"].dtype == object:
            df["condition_inv_score"] = df["condition"].map(condition_score).fillna(1.0)
        else:
            df["condition_inv_score"] = 1.0

        age_score = 1 + (df.get("age", pd.Series(np.zeros(len(df)))) / 80) * 0.3

        df["investment_score"] = (
            df["relative_value"] * 0.5
            + df["condition_inv_score"] * 0.3
            + (age_score / age_score.max()) * 0.2
        )

        top_investments = (
            df.nlargest(top_n, "investment_score")[
                [c for c in ["property_id", "city", "neighborhood", "price", "sqft",
                              "price_per_sqft", "bedrooms", "bathrooms", "condition",
                              "age", "investment_score"] if c in df.columns]
            ]
            .reset_index(drop=True)
        )
        logger.info(f"Identified top {top_n} investment opportunities")
        return top_investments

    def neighborhood_ranking(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Rank neighborhoods by composite attractiveness score.

        Args:
            df: Input DataFrame

        Returns:
            DataFrame with neighborhood rankings
        """
        if "neighborhood" not in df.columns:
            return pd.DataFrame()

        agg_dict: Dict[str, Any] = {
            "count": ("price", "count"),
            "median_price": ("price", "median"),
            "mean_price": ("price", "mean"),
            "price_std": ("price", "std"),
        }
        if "sqft" in df.columns:
            agg_dict["mean_sqft"] = ("sqft", "mean")
        if "age" in df.columns:
            agg_dict["mean_age"] = ("age", "mean")

        nbhd = df.groupby("neighborhood").agg(**agg_dict).query("count >= 5")

        nbhd["price_growth_potential"] = 1 / nbhd["price_std"].replace(0, np.nan).fillna(1)
        price_rank = nbhd["median_price"].rank(pct=True)
        count_rank = nbhd["count"].rank(pct=True)

        nbhd["attractiveness_score"] = price_rank * 0.6 + count_rank * 0.4
        nbhd = nbhd.sort_values("attractiveness_score", ascending=False)
        nbhd["rank"] = range(1, len(nbhd) + 1)

        logger.info(f"Ranked {len(nbhd)} neighborhoods")
        return nbhd.reset_index()

    def risk_assessment(self, df: pd.DataFrame) -> Dict:
        """
        Assess market risk factors.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with risk metrics and flags
        """
        risk_report = {}

        cv = df["price"].std() / df["price"].mean()
        risk_report["price_volatility"] = {
            "coefficient_of_variation": round(float(cv), 4),
            "risk_level": "High" if cv > 0.5 else "Medium" if cv > 0.3 else "Low",
        }

        q1 = df["price"].quantile(0.25)
        q3 = df["price"].quantile(0.75)
        iqr = q3 - q1
        outlier_count = int(((df["price"] < q1 - 1.5 * iqr) | (df["price"] > q3 + 1.5 * iqr)).sum())
        risk_report["outlier_risk"] = {
            "outlier_count": outlier_count,
            "outlier_pct": round(outlier_count / len(df) * 100, 2),
        }

        if "city" in df.columns:
            city_counts = df["city"].value_counts()
            concentration = float((city_counts / len(df)).max())
            risk_report["geographic_concentration"] = {
                "max_city_share": round(concentration * 100, 2),
                "risk_level": "High" if concentration > 0.5 else "Medium" if concentration > 0.3 else "Low",
            }

        if "age" in df.columns:
            old_stock_pct = float((df["age"] > 50).mean() * 100)
            risk_report["aging_stock"] = {
                "pct_over_50_years": round(old_stock_pct, 2),
                "risk_level": "High" if old_stock_pct > 40 else "Medium" if old_stock_pct > 20 else "Low",
            }

        logger.info("Risk assessment complete")
        return risk_report

    def market_projections(self, df: pd.DataFrame) -> Dict:
        """
        Compute simple market growth projections based on historical data.

        Args:
            df: Input DataFrame

        Returns:
            Dictionary with growth projections
        """
        projections = {}

        if "year_built" in df.columns:
            recent = df[df["year_built"] >= 2010]["price"]
            older = df[df["year_built"] < 2000]["price"]
            if len(recent) > 0 and len(older) > 0:
                appreciation = (recent.mean() - older.mean()) / older.mean() * 100
                projections["historical_appreciation_pct"] = round(float(appreciation), 2)
                projections["projected_1yr_growth_pct"] = round(float(appreciation / 20), 2)
                projections["projected_5yr_growth_pct"] = round(float(appreciation / 4), 2)

        if "city" in df.columns:
            city_growth = {}
            for city, group in df.groupby("city"):
                city_growth[city] = {
                    "median_price": round(float(group["price"].median()), 0),
                    "listing_count": int(len(group)),
                    "price_range": [round(float(group["price"].min()), 0), round(float(group["price"].max()), 0)],
                }
            projections["city_profiles"] = city_growth

        logger.info("Market projections complete")
        return projections

    def generate_insights(
        self,
        df: pd.DataFrame,
        model_metrics: Optional[Dict] = None,
        best_model_name: Optional[str] = None,
    ) -> Dict:
        """
        Generate comprehensive market insights.

        Args:
            df: Input DataFrame
            model_metrics: Dictionary of model evaluation metrics
            best_model_name: Name of the best-performing model

        Returns:
            Dictionary with all insights
        """
        insights: Dict[str, Any] = {
            "dataset_overview": {
                "total_records": int(len(df)),
                "total_features": int(len(df.columns)),
                "cities": df["city"].unique().tolist() if "city" in df.columns else [],
                "price_stats": {
                    "mean": round(float(df["price"].mean()), 0),
                    "median": round(float(df["price"].median()), 0),
                    "min": round(float(df["price"].min()), 0),
                    "max": round(float(df["price"].max()), 0),
                },
            },
            "market_segments": self.segment_analysis(df).to_dict(orient="records"),
            "neighborhood_rankings": self.neighborhood_ranking(df).head(20).to_dict(orient="records"),
            "risk_assessment": self.risk_assessment(df),
            "market_projections": self.market_projections(df),
        }

        if model_metrics:
            insights["model_performance"] = {
                name: {k: round(float(v), 4) for k, v in m.items()}
                for name, m in model_metrics.items()
            }
        if best_model_name:
            insights["best_model"] = best_model_name

        self.analysis_path.write_text(json.dumps(insights, indent=2, default=str))
        logger.info(f"Saved insights to {self.analysis_path}")
        return insights

    def print_summary(self, insights: Dict) -> None:
        """Print a human-readable summary of insights."""
        overview = insights.get("dataset_overview", {})
        price_stats = overview.get("price_stats", {})
        print("\n" + "=" * 60)
        print("  REAL ESTATE MARKET ANALYSIS — EXECUTIVE SUMMARY")
        print("=" * 60)
        print(f"  Records Analyzed : {overview.get('total_records', 'N/A'):,}")
        print(f"  Cities Covered   : {', '.join(overview.get('cities', []))}")
        print(f"  Mean Price       : ${price_stats.get('mean', 0):,.0f}")
        print(f"  Median Price     : ${price_stats.get('median', 0):,.0f}")
        print(f"  Price Range      : ${price_stats.get('min', 0):,.0f} – ${price_stats.get('max', 0):,.0f}")

        if "best_model" in insights:
            best = insights["best_model"]
            perf = insights.get("model_performance", {}).get(best, {})
            print(f"\n  Best Model       : {best}")
            print(f"  R² Score         : {perf.get('r2', 'N/A'):.4f}")
            print(f"  RMSE             : ${perf.get('rmse', 0):,.0f}")
            print(f"  MAE              : ${perf.get('mae', 0):,.0f}")

        risk = insights.get("risk_assessment", {})
        volatility = risk.get("price_volatility", {})
        print(f"\n  Price Volatility : {volatility.get('risk_level', 'N/A')} "
              f"(CV={volatility.get('coefficient_of_variation', 0):.3f})")
        print("=" * 60 + "\n")
