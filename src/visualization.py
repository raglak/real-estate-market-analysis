"""
Visualization Module for Real Estate Market Analysis

Creates comprehensive charts, plots, and visual analysis outputs.
"""

import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for script execution
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

logger = logging.getLogger(__name__)


class Visualizer:
    """Creates visualizations for real estate market analysis."""

    def __init__(self, config: Dict):
        """
        Initialize Visualizer with configuration.

        Args:
            config: Configuration dictionary from config.yaml
        """
        self.config = config
        self.viz_config = config.get("visualization", {})
        self.output_dir = Path(config.get("outputs", {}).get("visualizations", "outputs/visualizations"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.figsize = tuple(self.viz_config.get("figure_size", [12, 8]))
        self.dpi = self.viz_config.get("dpi", 100)
        self.save_format = self.viz_config.get("save_format", "png")

        try:
            plt.style.use("seaborn-v0_8-whitegrid")
        except OSError:
            plt.style.use("ggplot")

    def _save(self, fig: plt.Figure, filename: str) -> str:
        """Save figure to output directory and close it."""
        filepath = self.output_dir / f"{filename}.{self.save_format}"
        fig.savefig(filepath, dpi=self.dpi, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved visualization: {filepath}")
        return str(filepath)

    def plot_price_distribution(self, df: pd.DataFrame) -> str:
        """
        Plot price distribution with mean and median lines.

        Args:
            df: DataFrame containing 'price' column

        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)

        axes[0].hist(df["price"] / 1e6, bins=40, color="#2196F3", edgecolor="white", alpha=0.8)
        axes[0].axvline(df["price"].mean() / 1e6, color="#F44336", linestyle="--", linewidth=2, label=f"Mean: ${df['price'].mean()/1e6:.2f}M")
        axes[0].axvline(df["price"].median() / 1e6, color="#4CAF50", linestyle="--", linewidth=2, label=f"Median: ${df['price'].median()/1e6:.2f}M")
        axes[0].set_xlabel("Price ($ Millions)", fontsize=12)
        axes[0].set_ylabel("Count", fontsize=12)
        axes[0].set_title("Property Price Distribution", fontsize=14, fontweight="bold")
        axes[0].legend()

        log_prices = np.log1p(df["price"])
        axes[1].hist(log_prices, bins=40, color="#9C27B0", edgecolor="white", alpha=0.8)
        axes[1].set_xlabel("Log(Price + 1)", fontsize=12)
        axes[1].set_ylabel("Count", fontsize=12)
        axes[1].set_title("Log-Transformed Price Distribution", fontsize=14, fontweight="bold")

        fig.suptitle("Price Distribution Analysis", fontsize=16, fontweight="bold", y=1.02)
        plt.tight_layout()
        return self._save(fig, "price_distribution")

    def plot_correlation_heatmap(self, df: pd.DataFrame) -> str:
        """
        Plot correlation heatmap for numeric features.

        Args:
            df: Input DataFrame

        Returns:
            Path to saved figure
        """
        numeric_df = df.select_dtypes(include=[np.number])
        corr = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(14, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(
            corr,
            mask=mask,
            annot=True,
            fmt=".2f",
            cmap="RdYlGn",
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax,
        )
        ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=20)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        return self._save(fig, "correlation_heatmap")

    def plot_price_by_city(self, df: pd.DataFrame) -> str:
        """
        Box plot of price distribution by city.

        Args:
            df: DataFrame containing 'price' and 'city' columns

        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)

        city_order = df.groupby("city")["price"].median().sort_values(ascending=False).index.tolist()
        df_plot = df.copy()
        df_plot["price_millions"] = df_plot["price"] / 1e6

        sns.boxplot(data=df_plot, x="city", y="price_millions", order=city_order,
                    palette="husl", ax=axes[0])
        axes[0].set_title("Price Distribution by City", fontsize=14, fontweight="bold")
        axes[0].set_xlabel("City", fontsize=12)
        axes[0].set_ylabel("Price ($ Millions)", fontsize=12)
        axes[0].tick_params(axis="x", rotation=30)

        city_means = df_plot.groupby("city")["price_millions"].mean().reindex(city_order)
        bars = axes[1].bar(city_means.index, city_means.values, color=sns.color_palette("husl", len(city_means)))
        axes[1].set_title("Average Price by City", fontsize=14, fontweight="bold")
        axes[1].set_xlabel("City", fontsize=12)
        axes[1].set_ylabel("Average Price ($ Millions)", fontsize=12)
        axes[1].tick_params(axis="x", rotation=30)
        for bar, val in zip(bars, city_means.values):
            axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                        f"${val:.2f}M", ha="center", va="bottom", fontsize=9)

        fig.suptitle("Geographic Price Analysis", fontsize=16, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, "price_by_city")

    def plot_scatter_price_sqft(self, df: pd.DataFrame) -> str:
        """
        Scatter plot of price vs. square footage colored by property type.

        Args:
            df: Input DataFrame

        Returns:
            Path to saved figure
        """
        fig, ax = plt.subplots(figsize=self.figsize)

        if "property_type" in df.columns:
            prop_types = df["property_type"].unique()
            colors = sns.color_palette("husl", len(prop_types))
            for ptype, color in zip(prop_types, colors):
                mask = df["property_type"] == ptype
                ax.scatter(df.loc[mask, "sqft"], df.loc[mask, "price"] / 1e6,
                           alpha=0.5, s=20, color=color, label=ptype)
            ax.legend(title="Property Type", bbox_to_anchor=(1.05, 1))
        else:
            ax.scatter(df["sqft"], df["price"] / 1e6, alpha=0.5, s=20, color="#2196F3")

        z = np.polyfit(df["sqft"], df["price"] / 1e6, 1)
        p = np.poly1d(z)
        x_sorted = np.sort(df["sqft"])
        ax.plot(x_sorted, p(x_sorted), "r--", linewidth=2, label="Trend Line")
        ax.set_xlabel("Square Footage", fontsize=12)
        ax.set_ylabel("Price ($ Millions)", fontsize=12)
        ax.set_title("Price vs. Square Footage", fontsize=14, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, "price_vs_sqft")

    def plot_feature_importance(
        self, feature_names: List[str], importances: np.ndarray, model_name: str = "Model"
    ) -> str:
        """
        Horizontal bar chart of feature importances.

        Args:
            feature_names: List of feature names
            importances: Array of importance values
            model_name: Name of the model for the title

        Returns:
            Path to saved figure
        """
        n_show = min(20, len(feature_names))
        indices = np.argsort(importances)[-n_show:]
        sorted_features = [feature_names[i] for i in indices]
        sorted_importances = importances[indices]

        colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, n_show))
        fig, ax = plt.subplots(figsize=(10, max(6, n_show * 0.4)))
        bars = ax.barh(range(n_show), sorted_importances, color=colors)
        ax.set_yticks(range(n_show))
        ax.set_yticklabels(sorted_features, fontsize=10)
        ax.set_xlabel("Importance Score", fontsize=12)
        ax.set_title(f"Feature Importance - {model_name} (Top {n_show})", fontsize=14, fontweight="bold")

        for bar, val in zip(bars, sorted_importances):
            ax.text(bar.get_width() + max(sorted_importances) * 0.01, bar.get_y() + bar.get_height() / 2,
                    f"{val:.4f}", va="center", fontsize=8)

        plt.tight_layout()
        return self._save(fig, f"feature_importance_{model_name.lower().replace(' ', '_')}")

    def plot_model_comparison(self, metrics_dict: Dict[str, Dict]) -> str:
        """
        Bar chart comparing model performance metrics.

        Args:
            metrics_dict: Dict of model_name -> metrics dict (r2, rmse, mae)

        Returns:
            Path to saved figure
        """
        models = list(metrics_dict.keys())
        metrics = ["r2", "rmse", "mae"]
        metric_labels = ["R² Score", "RMSE ($)", "MAE ($)"]

        fig, axes = plt.subplots(1, 3, figsize=(16, 6))
        colors = sns.color_palette("husl", len(models))

        for ax, metric, label in zip(axes, metrics, metric_labels):
            values = [metrics_dict[m].get(metric, 0) for m in models]
            bars = ax.bar(models, values, color=colors)
            ax.set_title(label, fontsize=13, fontweight="bold")
            ax.set_ylabel(label, fontsize=11)
            ax.tick_params(axis="x", rotation=30)
            for bar, val in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.01,
                        f"{val:.3f}" if metric == "r2" else f"${val:,.0f}",
                        ha="center", va="bottom", fontsize=9)

        fig.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, "model_comparison")

    def plot_actual_vs_predicted(
        self, y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "Model"
    ) -> str:
        """
        Scatter plot of actual vs. predicted prices.

        Args:
            y_true: Array of actual values
            y_pred: Array of predicted values
            model_name: Name of the model

        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)

        axes[0].scatter(y_true / 1e6, y_pred / 1e6, alpha=0.4, s=20, color="#2196F3")
        min_val = min(y_true.min(), y_pred.min()) / 1e6
        max_val = max(y_true.max(), y_pred.max()) / 1e6
        axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect Prediction")
        axes[0].set_xlabel("Actual Price ($ Millions)", fontsize=12)
        axes[0].set_ylabel("Predicted Price ($ Millions)", fontsize=12)
        axes[0].set_title(f"Actual vs. Predicted - {model_name}", fontsize=13, fontweight="bold")
        axes[0].legend()

        residuals = (y_pred - y_true) / y_true * 100
        axes[1].scatter(y_pred / 1e6, residuals, alpha=0.4, s=20, color="#9C27B0")
        axes[1].axhline(0, color="red", linestyle="--", linewidth=2)
        axes[1].set_xlabel("Predicted Price ($ Millions)", fontsize=12)
        axes[1].set_ylabel("Residual (%)", fontsize=12)
        axes[1].set_title(f"Residual Plot - {model_name}", fontsize=13, fontweight="bold")

        plt.tight_layout()
        name = model_name.lower().replace(" ", "_")
        return self._save(fig, f"actual_vs_predicted_{name}")

    def plot_price_trends(self, df: pd.DataFrame) -> str:
        """
        Plot average price trends by decade built.

        Args:
            df: DataFrame containing price and year_built

        Returns:
            Path to saved figure
        """
        fig, axes = plt.subplots(1, 2, figsize=self.figsize)

        if "year_built" in df.columns:
            df_t = df.copy()
            df_t["decade"] = (df_t["year_built"] // 10) * 10
            decade_prices = df_t.groupby("decade")["price"].agg(["mean", "count"]).reset_index()
            decade_prices = decade_prices[decade_prices["count"] >= 5]

            axes[0].plot(decade_prices["decade"], decade_prices["mean"] / 1e6,
                        marker="o", linewidth=2, color="#2196F3", markersize=8)
            axes[0].fill_between(decade_prices["decade"], decade_prices["mean"] / 1e6,
                                alpha=0.2, color="#2196F3")
            axes[0].set_xlabel("Decade Built", fontsize=12)
            axes[0].set_ylabel("Average Price ($ Millions)", fontsize=12)
            axes[0].set_title("Average Price by Decade Built", fontsize=14, fontweight="bold")

        if "bedrooms" in df.columns:
            bed_prices = df.groupby("bedrooms")["price"].agg(["mean", "count"]).reset_index()
            bed_prices = bed_prices[bed_prices["count"] >= 5]
            axes[1].bar(bed_prices["bedrooms"], bed_prices["mean"] / 1e6,
                       color=sns.color_palette("Blues_d", len(bed_prices)))
            axes[1].set_xlabel("Number of Bedrooms", fontsize=12)
            axes[1].set_ylabel("Average Price ($ Millions)", fontsize=12)
            axes[1].set_title("Average Price by Bedroom Count", fontsize=14, fontweight="bold")
            axes[1].xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

        fig.suptitle("Market Trend Analysis", fontsize=16, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, "price_trends")

    def plot_neighborhood_analysis(self, df: pd.DataFrame) -> str:
        """
        Visualize top and bottom neighborhoods by median price.

        Args:
            df: DataFrame containing neighborhood and price columns

        Returns:
            Path to saved figure
        """
        if "neighborhood" not in df.columns:
            logger.warning("No neighborhood column found")
            return ""

        nbhd_stats = (
            df.groupby("neighborhood")["price"]
            .agg(["median", "count"])
            .rename(columns={"median": "median_price", "count": "listing_count"})
            .query("listing_count >= 5")
            .sort_values("median_price", ascending=False)
        )

        n_show = min(15, len(nbhd_stats))
        top_n = nbhd_stats.head(n_show)
        bottom_n = nbhd_stats.tail(n_show).sort_values("median_price")

        fig, axes = plt.subplots(1, 2, figsize=(16, 7))

        colors_top = plt.cm.RdYlGn(np.linspace(0.6, 0.95, n_show))
        axes[0].barh(range(n_show), top_n["median_price"] / 1e6, color=colors_top)
        axes[0].set_yticks(range(n_show))
        axes[0].set_yticklabels(top_n.index, fontsize=9)
        axes[0].set_xlabel("Median Price ($ Millions)", fontsize=12)
        axes[0].set_title(f"Top {n_show} Neighborhoods by Price", fontsize=13, fontweight="bold")

        colors_bot = plt.cm.RdYlGn(np.linspace(0.1, 0.45, n_show))
        axes[1].barh(range(n_show), bottom_n["median_price"] / 1e6, color=colors_bot)
        axes[1].set_yticks(range(n_show))
        axes[1].set_yticklabels(bottom_n.index, fontsize=9)
        axes[1].set_xlabel("Median Price ($ Millions)", fontsize=12)
        axes[1].set_title(f"Bottom {n_show} Neighborhoods by Price", fontsize=13, fontweight="bold")

        fig.suptitle("Neighborhood Price Analysis", fontsize=16, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, "neighborhood_analysis")

    def plot_amenity_impact(self, df: pd.DataFrame) -> str:
        """
        Visualize the price impact of property amenities.

        Args:
            df: Input DataFrame

        Returns:
            Path to saved figure
        """
        amenities = {
            "has_pool": "Swimming Pool",
            "has_basement": "Basement",
            "has_ac": "Air Conditioning",
            "has_fireplace": "Fireplace",
        }
        amenities = {k: v for k, v in amenities.items() if k in df.columns}
        if not amenities:
            return ""

        impacts = []
        for col, label in amenities.items():
            with_amenity = df[df[col] == 1]["price"].mean()
            without_amenity = df[df[col] == 0]["price"].mean()
            pct_increase = (with_amenity - without_amenity) / without_amenity * 100
            impacts.append({"amenity": label, "pct_increase": pct_increase,
                           "with": with_amenity, "without": without_amenity})

        impact_df = pd.DataFrame(impacts).sort_values("pct_increase", ascending=False)

        fig, axes = plt.subplots(1, 2, figsize=self.figsize)

        colors = ["#4CAF50" if v > 0 else "#F44336" for v in impact_df["pct_increase"]]
        axes[0].bar(impact_df["amenity"], impact_df["pct_increase"], color=colors)
        axes[0].axhline(0, color="black", linewidth=0.8)
        axes[0].set_title("Price Premium for Amenities (%)", fontsize=13, fontweight="bold")
        axes[0].set_ylabel("Price Increase (%)", fontsize=12)
        axes[0].tick_params(axis="x", rotation=15)

        x = np.arange(len(impact_df))
        width = 0.35
        axes[1].bar(x - width / 2, impact_df["with"] / 1e6, width, label="With Amenity", color="#4CAF50", alpha=0.8)
        axes[1].bar(x + width / 2, impact_df["without"] / 1e6, width, label="Without Amenity", color="#F44336", alpha=0.8)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(impact_df["amenity"], rotation=15, ha="right")
        axes[1].set_ylabel("Average Price ($ Millions)", fontsize=12)
        axes[1].set_title("Average Price: With vs. Without Amenity", fontsize=13, fontweight="bold")
        axes[1].legend()

        fig.suptitle("Amenity Impact on Property Price", fontsize=16, fontweight="bold")
        plt.tight_layout()
        return self._save(fig, "amenity_impact")
