# AI-Powered Sales Forecasting Dashboard

A Python-based machine learning project that analyzes retail sales data, forecasts future sales, and generates an interactive dashboard using Plotly.

## Project Overview

This project demonstrates an end-to-end machine learning workflow for retail sales forecasting.

It generates sample retail sales data, performs feature engineering, trains a Random Forest regression model, predicts sales for the next 90 days, and creates an interactive HTML dashboard.

**Note:** The current implementation uses synthetically generated sales data. It is intended for learning and demonstration, not as a validated production forecasting system.

## Key Features

- Synthetic retail sales data generation
- Data preprocessing and feature engineering
- Random Forest regression model
- Chronological train-test split
- 90-day recursive sales forecasting
- Store-wise and category-wise sales analysis
- Seasonal pattern analysis
- Feature importance analysis
- Interactive Plotly dashboard
- CSV export of forecast results and feature importance
- Automated business insights and recommendations

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation |
| NumPy | Numerical computation |
| Scikit-learn | Random Forest and model evaluation |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive dashboard |

## Machine Learning Approach

**Algorithm:** Random Forest Regressor

The model uses 17 engineered features, including:

- Date features: Year, Month, Day, DayOfWeek, Quarter, WeekOfYear
- Store, Category and Region encoding
- Lag features: 1-day, 7-day and 30-day sales
- Moving averages: 7-day and 30-day
- Seasonal indicators: Holiday season, Summer and Weekend

### Model Evaluation

The dataset is divided chronologically into training and testing sets to preserve time order.

| Metric | Result |
|---|---:|
| Training MAE | 215.99 |
| Test MAE | 311.76 |
| Average 90-day backtest MAE | 305.46 |

### Baseline Comparison

Three separate 90-day historical forecasting windows were evaluated using recursive predictions.

| Forecasting Method | Average MAE |
|---|---:|
| Random Forest | 305.46 |
| Previous Day Baseline | 466.22 |
| Previous Week Baseline | 482.14 |

Random Forest achieved approximately 34.5% lower MAE than the Previous Day baseline across these test windows.

**Important:** These results are based on synthetic data and a limited number of historical test windows. They do not establish real-world forecasting accuracy.

## Dashboard Visualizations

The generated dashboard includes:

1. Sales Trend
2. Sales by Category
3. Sales by Store Performance
4. Seasonal Pattern Analysis
5. Feature Importance
6. Monthly Sales Comparison

It also displays business insights, sales summaries, and forecast recommendations.

## Project Structure

```text
AI-Powered-Sales-Forecasting-Dashboard/
│
├── outputs/
│   ├── future_forecast.csv
│   └── feature_importance.csv
│
├── dashboard.py
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
└── sales_forecasting_dashboard.html
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd AI-Powered-Sales-Forecasting-Dashboard
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Project

```bash
python main.py
```

## Generated Outputs

After successful execution, the project generates:

- `sales_forecasting_dashboard.html` — Interactive dashboard
- `outputs/future_forecast.csv` — 90-day sales forecast
- `outputs/feature_importance.csv` — Model feature importance
- `sales_forecasting.log` — Execution log

Open `sales_forecasting_dashboard.html` in a web browser to explore the visualizations.

## Current Dataset Configuration

The sample data generator creates:

- 3 years of historical daily sales data
- 5 stores
- 6 product categories
- 5 regions
- 32,850 generated records

The forecasting pipeline produces 90 days of predictions for 30 store-category combinations, resulting in 2,700 forecast records.

## Limitations and Future Improvements

- Evaluate the model on real-world retail datasets.
- Explore additional forecasting algorithms.
- Improve model validation using more historical periods.
- Add support for external datasets.
- Improve dashboard filtering and deployment.
- Monitor forecast performance as new actual sales data becomes available.

## Author

**Aditya Vardhan Malviya**

MCA – Data Science and Informatics  
National Institute of Technology, Patna

GitHub: https://github.com/01aadii