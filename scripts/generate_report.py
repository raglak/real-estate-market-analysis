"""
Report Generation Script for Real Estate Market Analysis

Generates a comprehensive HTML analysis report.

Usage:
    python scripts/generate_report.py [--config config.yaml]
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Real Estate Market Analysis Report</title>
    <style>
        body {{ font-family: 'Segoe UI', Arial, sans-serif; background: #f5f6fa; color: #333; margin: 0; padding: 0; }}
        .header {{ background: linear-gradient(135deg, #1565C0, #0288D1); color: white; padding: 40px; text-align: center; }}
        .header h1 {{ margin: 0; font-size: 2.4em; }}
        .header p {{ margin: 10px 0 0; font-size: 1.1em; opacity: 0.9; }}
        .container {{ max-width: 1100px; margin: 30px auto; padding: 0 20px; }}
        .card {{ background: white; border-radius: 10px; box-shadow: 0 2px 12px rgba(0,0,0,0.1); margin-bottom: 30px; padding: 30px; }}
        h2 {{ color: #1565C0; border-bottom: 2px solid #e3f2fd; padding-bottom: 10px; }}
        .metric-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; }}
        .metric-box {{ background: #e3f2fd; border-radius: 8px; padding: 20px; text-align: center; }}
        .metric-box .value {{ font-size: 2em; font-weight: bold; color: #1565C0; }}
        .metric-box .label {{ font-size: 0.9em; color: #555; margin-top: 5px; }}
        table {{ width: 100%; border-collapse: collapse; font-size: 0.92em; }}
        th {{ background: #1565C0; color: white; padding: 10px 14px; text-align: left; }}
        td {{ padding: 9px 14px; border-bottom: 1px solid #ecf0f1; }}
        tr:nth-child(even) {{ background: #f8f9fa; }}
        .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px; font-size: 0.82em; font-weight: bold; }}
        .badge-low {{ background: #c8e6c9; color: #2e7d32; }}
        .badge-medium {{ background: #fff9c4; color: #f57f17; }}
        .badge-high {{ background: #ffcdd2; color: #c62828; }}
        .footer {{ text-align: center; padding: 30px; color: #888; font-size: 0.9em; }}
    </style>
</head>
<body>
<div class="header">
    <h1>🏠 Real Estate Market Analysis Report</h1>
    <p>Generated on {generated_at} &nbsp;|&nbsp; Advanced Predictive Modeling &amp; Market Intelligence</p>
</div>
<div class="container">

    <div class="card">
        <h2>📊 Dataset Overview</h2>
        <div class="metric-grid">
            <div class="metric-box"><div class="value">{total_records:,}</div><div class="label">Properties Analyzed</div></div>
            <div class="metric-box"><div class="value">${mean_price:,.0f}</div><div class="label">Average Price</div></div>
            <div class="metric-box"><div class="value">${median_price:,.0f}</div><div class="label">Median Price</div></div>
            <div class="metric-box"><div class="value">{cities_count}</div><div class="label">Cities Covered</div></div>
        </div>
        <p style="margin-top:20px;"><strong>Cities:</strong> {cities}</p>
        <p><strong>Price Range:</strong> ${min_price:,.0f} – ${max_price:,.0f}</p>
    </div>

    <div class="card">
        <h2>🤖 Model Performance</h2>
        {model_table}
        <p style="margin-top:16px;"><strong>🏆 Best Model:</strong> {best_model}</p>
    </div>

    <div class="card">
        <h2>🏘️ Market Segments</h2>
        {segment_table}
    </div>

    <div class="card">
        <h2>⚠️ Risk Assessment</h2>
        {risk_table}
    </div>

    <div class="card">
        <h2>📈 Market Projections</h2>
        {projections_section}
    </div>

    <div class="card">
        <h2>🏆 Top Neighborhoods</h2>
        {neighborhood_table}
    </div>

</div>
<div class="footer">Real Estate Market Analysis &copy; {year} | Built with Python, Scikit-learn, XGBoost &amp; LightGBM</div>
</body>
</html>"""


def badge(level: str) -> str:
    cls = {"Low": "badge-low", "Medium": "badge-medium", "High": "badge-high"}.get(level, "")
    return f'<span class="badge {cls}">{level}</span>'


def build_model_table(model_perf: dict, best_model: str) -> str:
    if not model_perf:
        return "<p>No model metrics available.</p>"
    rows = ""
    for name, m in sorted(model_perf.items(), key=lambda x: -x[1].get("r2", 0)):
        star = " ⭐" if name == best_model else ""
        rows += f"<tr><td><strong>{name}{star}</strong></td><td>{m.get('r2', 0):.4f}</td><td>${m.get('rmse', 0):,.0f}</td><td>${m.get('mae', 0):,.0f}</td><td>{m.get('mape', 0):.2f}%</td></tr>"
    return f"<table><tr><th>Model</th><th>R²</th><th>RMSE</th><th>MAE</th><th>MAPE</th></tr>{rows}</table>"


def build_segment_table(segments: list) -> str:
    if not segments:
        return "<p>No segment data.</p>"
    rows = ""
    for seg in segments:
        rows += (
            f"<tr><td>{seg.get('market_segment','')}</td>"
            f"<td>{seg.get('count', 0):,}</td>"
            f"<td>${seg.get('median_price', 0):,.0f}</td>"
            f"<td>{seg.get('mean_sqft', 0):,.0f} sqft</td>"
            f"<td>{seg.get('mean_bedrooms', 0):.1f}</td></tr>"
        )
    return f"<table><tr><th>Segment</th><th>Count</th><th>Median Price</th><th>Avg SqFt</th><th>Avg Beds</th></tr>{rows}</table>"


def build_risk_table(risk: dict) -> str:
    rows = ""
    vol = risk.get("price_volatility", {})
    if vol:
        rows += f"<tr><td>Price Volatility (CV)</td><td>{vol.get('coefficient_of_variation', 0):.3f}</td><td>{badge(vol.get('risk_level',''))}</td></tr>"
    outlier = risk.get("outlier_risk", {})
    if outlier:
        rows += f"<tr><td>Price Outliers</td><td>{outlier.get('outlier_count', 0)} ({outlier.get('outlier_pct', 0):.1f}%)</td><td>—</td></tr>"
    geo = risk.get("geographic_concentration", {})
    if geo:
        rows += f"<tr><td>Geographic Concentration</td><td>{geo.get('max_city_share', 0):.1f}% in top city</td><td>{badge(geo.get('risk_level',''))}</td></tr>"
    aging = risk.get("aging_stock", {})
    if aging:
        rows += f"<tr><td>Aging Stock (>50 yrs)</td><td>{aging.get('pct_over_50_years', 0):.1f}%</td><td>{badge(aging.get('risk_level',''))}</td></tr>"
    return f"<table><tr><th>Risk Factor</th><th>Value</th><th>Level</th></tr>{rows}</table>"


def build_projections_section(projections: dict) -> str:
    parts = []
    if "historical_appreciation_pct" in projections:
        parts.append(f"<p><strong>Historical Appreciation:</strong> {projections['historical_appreciation_pct']:.1f}%</p>")
        parts.append(f"<p><strong>Projected 1-Year Growth:</strong> {projections.get('projected_1yr_growth_pct', 0):.2f}%</p>")
        parts.append(f"<p><strong>Projected 5-Year Growth:</strong> {projections.get('projected_5yr_growth_pct', 0):.2f}%</p>")
    if "city_profiles" in projections:
        rows = ""
        for city, profile in projections["city_profiles"].items():
            rows += f"<tr><td>{city}</td><td>${profile.get('median_price', 0):,.0f}</td><td>{profile.get('listing_count', 0)}</td></tr>"
        parts.append(f"<table><tr><th>City</th><th>Median Price</th><th>Listings</th></tr>{rows}</table>")
    return "\n".join(parts) if parts else "<p>No projection data.</p>"


def build_neighborhood_table(nbhds: list) -> str:
    if not nbhds:
        return "<p>No neighborhood data.</p>"
    rows = ""
    for n in nbhds[:15]:
        rows += (
            f"<tr><td>{n.get('rank', '')}</td>"
            f"<td>{n.get('neighborhood', '')}</td>"
            f"<td>${n.get('median_price', 0):,.0f}</td>"
            f"<td>{n.get('count', 0)}</td>"
            f"<td>{n.get('attractiveness_score', 0):.3f}</td></tr>"
        )
    return f"<table><tr><th>Rank</th><th>Neighborhood</th><th>Median Price</th><th>Listings</th><th>Score</th></tr>{rows}</table>"


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate HTML analysis report")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        config = yaml.safe_load(f)

    insights_path = ROOT / config["data"]["analysis_path"]
    if not insights_path.exists():
        logger.error(f"Insights file not found: {insights_path}. Run train_pipeline.py first.")
        sys.exit(1)

    with open(insights_path) as f:
        insights = json.load(f)

    overview = insights.get("dataset_overview", {})
    price_stats = overview.get("price_stats", {})
    model_perf = insights.get("model_performance", {})
    best_model = insights.get("best_model", "")

    html = HTML_TEMPLATE.format(
        generated_at=datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z"),
        year=datetime.now().year,
        total_records=overview.get("total_records", 0),
        mean_price=price_stats.get("mean", 0),
        median_price=price_stats.get("median", 0),
        min_price=price_stats.get("min", 0),
        max_price=price_stats.get("max", 0),
        cities=", ".join(overview.get("cities", [])),
        cities_count=len(overview.get("cities", [])),
        model_table=build_model_table(model_perf, best_model),
        best_model=best_model,
        segment_table=build_segment_table(insights.get("market_segments", [])),
        risk_table=build_risk_table(insights.get("risk_assessment", {})),
        projections_section=build_projections_section(insights.get("market_projections", {})),
        neighborhood_table=build_neighborhood_table(insights.get("neighborhood_rankings", [])),
    )

    report_path = ROOT / config["outputs"]["reports"] / "market_analysis_report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html)
    logger.info(f"Report saved to {report_path}")
    print(f"✅ Report generated: {report_path}")


if __name__ == "__main__":
    main()
