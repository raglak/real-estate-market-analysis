# 🏠 Advanced Real Estate Market Analysis

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.1%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-1.7%2B-red.svg)](https://xgboost.readthedocs.io/)

A **production-ready** real estate market analysis system featuring predictive modeling, deep data analysis, and professional reporting — designed to demonstrate advanced data science skills for your resume.

---

## 📌 Project Highlights

| Capability | Details |
|---|---|
| **Dataset** | 1,200+ synthetic property records across 5 US cities |
| **Models** | Linear Regression, Ridge, Random Forest, XGBoost, LightGBM |
| **Target Accuracy** | R² > 0.85 on test data |
| **Visualizations** | 9+ high-quality charts (heatmaps, scatter plots, bar charts, trend plots) |
| **Notebooks** | 5 interactive Jupyter notebooks |
| **Analysis** | Market segmentation, investment scoring, risk assessment, projections |

---

## 🗂️ Project Structure

```
real-estate-market-analysis/
├── README.md
├── requirements.txt
├── config.yaml                        # Centralized configuration
├── .gitignore
├── data/
│   ├── raw/
│   │   └── real_estate_data.csv       # Generated on first run
│   ├── processed/
│   │   └── cleaned_data.csv
│   └── analysis/
│       └── insights.json              # Auto-generated market insights
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Dataset overview & statistics
│   ├── 02_eda_analysis.ipynb          # Statistical & correlation analysis
│   ├── 03_feature_engineering.ipynb   # Feature creation & transformation
│   ├── 04_predictive_modeling.ipynb   # Model training, evaluation & comparison
│   └── 05_market_analysis.ipynb       # Business intelligence & recommendations
├── src/
│   ├── __init__.py
│   ├── data_processing.py             # Loading, cleaning, normalization, splitting
│   ├── feature_engineering.py         # Derived features, interactions, location stats
│   ├── visualization.py               # All chart generation
│   ├── models.py                      # ML models, evaluation, persistence
│   └── analysis.py                    # Business intelligence & market analysis
├── scripts/
│   ├── train_pipeline.py              # End-to-end training pipeline
│   ├── predict.py                     # Predict price for a new property
│   └── generate_report.py             # Generate HTML analysis report
├── outputs/
│   ├── visualizations/                # PNG chart files
│   ├── reports/                       # HTML reports
│   └── models/                        # Saved .joblib model files
└── tests/
    └── test_models.py                 # Pytest unit & integration tests
```

---

## 🚀 Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/raglak/real-estate-market-analysis.git
cd real-estate-market-analysis
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the full training pipeline

```bash
python scripts/train_pipeline.py
```

This will:
- Generate a 1,200-record synthetic dataset (if not already present)
- Clean and engineer features
- Train 5 ML models (Linear Regression, Ridge, Random Forest, XGBoost, LightGBM)
- Generate 9+ visualizations in `outputs/visualizations/`
- Save trained models to `outputs/models/`
- Write market insights to `data/analysis/insights.json`

### 4. Generate the HTML report

```bash
python scripts/generate_report.py
```

Open `outputs/reports/market_analysis_report.html` in your browser.

### 5. Predict a new property price

```bash
python scripts/predict.py \
  --model outputs/models/random_forest_model.joblib \
  --city Austin \
  --neighborhood Downtown \
  --sqft 2000 \
  --bedrooms 3 \
  --bathrooms 2 \
  --age 10 \
  --condition Good \
  --has_pool 0 \
  --has_ac 1 \
  --garage_spaces 2 \
  --lot_size 0.25 \
  --property_type "Single Family"
```

### 6. Run tests

```bash
pytest tests/ -v
```

### 7. Explore the notebooks

```bash
jupyter notebook
```

Then open any of the 5 notebooks in the `notebooks/` folder.

---

## 📊 Dataset Features

| Category | Features |
|---|---|
| **Geographic** | city, state, neighborhood, zip_code, latitude, longitude |
| **Property** | price, sqft, bedrooms, bathrooms, lot_size, year_built, age |
| **Type & Condition** | property_type, condition |
| **Amenities** | has_pool, has_basement, has_ac, has_fireplace, garage_spaces |
| **Temporal** | last_sale_date |

Cities covered: **Austin TX**, **Denver CO**, **Nashville TN**, **Phoenix AZ**, **Seattle WA**

---

## 🤖 Models & Performance

| Model | Expected R² |
|---|---|
| Linear Regression | ~0.70 |
| Ridge Regression | ~0.70 |
| Random Forest | ~0.88 |
| XGBoost | ~0.90 |
| LightGBM | ~0.90 |

> Actual results depend on the generated dataset and configuration.

---

## ⚙️ Configuration

All key parameters are in `config.yaml`:

- **data_generation**: number of records, cities, base prices
- **processing**: outlier method, test split ratio, scaling method
- **models**: hyperparameters for each model
- **visualization**: figure size, DPI, output format

---

## 📈 Engineered Features

- **Interaction**: `total_rooms`, `bed_bath_ratio`, `sqft_per_bedroom`, `total_amenities`
- **Location**: `nbhd_price_mean/median/std`, `city_price_mean/median`, `dist_from_center`
- **Temporal**: `property_age`, `decade_built`, `is_new_construction`, `years_since_sale`
- **Quality**: `condition_score`, `quality_index`

---

## 📉 Visualizations Generated

1. Price distribution (histogram + log-transformed)
2. Correlation heatmap
3. Price by city (box plot + bar chart)
4. Price vs. square footage (scatter plot)
5. Feature importance (top 20 features)
6. Model comparison (R², RMSE, MAE)
7. Actual vs. predicted prices + residuals
8. Price trends by decade / bedroom count
9. Neighborhood analysis (top/bottom 15)
10. Amenity impact on price

---

## 🏢 Business Analysis

- **Market Segmentation**: Budget / Mid-Range / Upper-Mid / Luxury
- **Investment Scoring**: Relative value, condition, age-based opportunity ranking
- **Neighborhood Rankings**: Composite attractiveness score
- **Risk Assessment**: Price volatility, outlier risk, geographic concentration
- **Market Projections**: Historical appreciation, 1-year and 5-year growth estimates

---

## 🛠️ Tech Stack

- **Data**: Pandas, NumPy
- **ML**: Scikit-learn, XGBoost, LightGBM
- **Visualization**: Matplotlib, Seaborn
- **Statistical Analysis**: SciPy, Statsmodels
- **Utilities**: Joblib, PyYAML, Jupyter

---

## 📄 License

This project is released under the MIT License.

