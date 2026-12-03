# Ames Housing Price Prediction

[![QA & Security](https://github.com/GaneshArwan/housing_price_prediction/actions/workflows/ml_pipeline.yml/badge.svg)](https://github.com/GaneshArwan/housing_price_prediction/actions/workflows/ml_pipeline.yml)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ames-housing-price-predictor.streamlit.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GaneshArwan/housing_price_prediction/blob/main/notebooks/analysis.ipynb)
![Python 3.11](https://img.shields.io/badge/Python-3.11-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-green)

Regression pipeline predicting residential sale prices in Ames, Iowa (2006–2010), with ordinal quality encoding, log-target gradient boosting, 5-fold cross-validation, calibrated 80% conformal prediction intervals, Pydantic output guardrails, MLflow tracking, an interactive Streamlit app, a Colab notebook, and an automated two-column IEEE PDF report.

- **Live App:** https://ames-housing-price-predictor.streamlit.app/
- **Colab Notebook:** https://colab.research.google.com/github/GaneshArwan/housing_price_prediction/blob/main/notebooks/analysis.ipynb
- **IEEE Report:** [Housing_Price_Prediction_Report.pdf](reports/figures/Housing_Price_Prediction_Report.pdf)

## Dataset
- **Source:** Ames Housing Dataset (De Cock, 2011) — `2,930` sales across `81` columns (`80` explanatory variables plus `Sale_Price`).
- **Target distribution:** Prices range from `$12,789` to `$755,000` (mean `$180,796`, median `$160,000`, SD `$79,887`, skewness `1.74`). Only `64` sales (`2.2%`) equal or exceed `$400,000`.
- **Missing data:** In this mirror, `NaN` values appear in `Misc_Feature` (`2,824`) and `Mas_Vnr_Type` (`1,775`), both filled with `'Unknown'`. Zero-valued `Lot_Frontage` (`490` rows) and `'No_Garage'` `Garage_Type` (`157` rows) are already encoded in the CSV.

## Pipeline Design
1. **Ordinal & Categorical Preprocessing (`src/data_loader.py`):** Drops legacy identifier/sparse columns if present (`Id`, `PID`, `Alley`, `PoolQC`, `Fence`, `MiscFeature`), renames `Sale_Price` to `SalePrice`, maps 7 ordered quality/condition columns (`Overall_Qual`, `Overall_Cond` on `1–10`; `Exter_Qual`, `Exter_Cond`, `Kitchen_Qual`, `Bsmt_Qual`, `Heating_QC` on `0–5`) to numeric scales, imputes numeric `NaN`s with medians and categorical `NaN`s with `'Unknown'`, and one-hot encodes remaining categoricals (`drop_first=True` during training, yielding `270` features).
2. **Modeling & Uncertainty (`src/train.py`, `src/predict.py`):** Compares OLS `LinearRegression`, `RandomForestRegressor` (`n_estimators=100`, `max_depth=None`), and `HistGradientBoostingRegressor` (`max_iter=300`, `learning_rate=0.05`, `max_depth=5`) with `log1p`/`expm1` target transformation on an 80/20 split (`2,344` train / `586` test). Five-fold cross-validation estimates stability and calibrates out-of-fold 80% multiplicative conformal prediction intervals (`q80_log`).
3. **Inference Parity & Guardrails (`app.py`, `src/guardrails.py`):** Single-row Streamlit inference uses `drop_first=False` and reindexes onto the `270` training columns, validates `Year_Remod_Add >= Year_Built` and `First_Flr_SF <= Gr_Liv_Area`, enforces `ALLOWED_MODELS`, and rejects non-finite outputs or prices outside `$1,000`–`$10,000,000`.

## Holdout & Cross-Validation Results (`n=586`)
| Metric | Linear Regression | Random Forest | HistGBR (`log1p`) |
|---|---:|---:|---:|
| Holdout RMSE | \$30,624.87 | \$26,320.52 | **\$23,623.63** |
| Relative RMSE (% Median \$160,000) | 19.14% | 16.45% | **14.76%** |
| MAE | \$18,049.07 | \$15,762.36 | **\$14,491.89** |
| R² | 0.8830 | 0.9136 | **0.9304** |
| MAPE | 10.11% | 8.47% | **7.66%** |
| 5-Fold CV RMSE (Mean ± SD) | \$31,934 ± \$3,249 | \$25,628 ± \$1,111 | **\$22,624 ± \$1,282** |
| Standard Homes RMSE (<\$400k, `n=566`) | \$25,762.31 | \$22,365.85 | **\$19,540.30** |
| Luxury Homes RMSE (≥\$400k, `n=20`) | \$93,259.63 | \$78,368.47 | **\$74,471.61** |

## Findings & Limitations
1. **Ordinal encoding unlocks quality signals:** Mapping quality/condition labels to integers restores `Overall_Qual` as the #1 Pearson correlation (`r=0.7993`) and #1 holdout permutation driver (`+$26,946` RMSE increase when permuted), followed by `Gr_Liv_Area` (`r=0.7068`, `+$14,769`), `Total_Bsmt_SF` (`+$5,453`), and `Garage_Cars` (`+$5,304`).
2. **Log-target gradient boosting improves accuracy and tail error:** Switching from one-hot Random Forest (`RMSE $28,471.76`, `R²=0.8989`, max error `$284,664`) to ordinal + `log1p` `HistGradientBoostingRegressor` cuts RMSE by `17.0%` (`$23,623.63`, `R²=0.9304`) and halves worst-case error (`$163,728`).
3. **Interactive decision context (`app.py`):** Displays calibrated 80% prediction ranges, estimated `$/sqft`, neighborhood median comparison, local price distribution plots, scenario presets (`Starter Home`, `Median Ames Home`, `Luxury Custom Home`), and live benchmark tables.
4. **Remaining limits:** Luxury sales (`≥$400k`, `2.2%` of data) still show `3.81x` higher RMSE than standard homes, and `Garage_Cars` vs. `Garage_Area` (`r=0.89`) share collinear attribution.

## Quickstart
```bash
git clone https://github.com/GaneshArwan/housing_price_prediction.git
cd housing_price_prediction
python -m venv venv
venv\Scripts\activate        # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt

python -m src.train
python -m src.evaluate
python -m src.generate_pdf_report
python -m src.predict
streamlit run app.py
pytest
```

Run in Docker:
```bash
docker build -t housing-price-predictor . && docker run -p 8501:8501 housing-price-predictor
```

## Project Structure
```
housing_price_prediction/
├── .github/workflows/ml_pipeline.yml   # Path-filtered Bandit + Pytest CI
├── .streamlit/config.toml              # Light editorial theme configuration
├── data/ames_housing.csv               # Static Ames Housing dataset (2,930 x 81)
├── notebooks/analysis.ipynb            # Self-contained Colab analysis notebook
├── reports/figures/
│   ├── correlation_heatmap.png
│   ├── feature_importance.png
│   ├── residual_plot.png
│   └── Housing_Price_Prediction_Report.pdf
├── src/
│   ├── config.py                       # Pydantic configuration schemas
│   ├── data_loader.py                  # Ingestion, ordinal mapping, and preprocessing
│   ├── evaluate.py                     # Permutation importance, residual, and heatmap plots
│   ├── format_utils.py                 # Babel currency and RMSE formatting
│   ├── generate_pdf_report.py          # Data-driven IEEE two-column PDF generator
│   ├── guardrails.py                   # Pydantic + finite-number prediction guardrails
│   ├── predict.py                      # Guardrailed inference and 80% conformal intervals
│   └── train.py                        # 3-model training, 5-fold CV, and MLflow logging
├── tests/                              # Unit, guardrail, report, and Streamlit UI tests
├── app.py                              # Self-bootstrapping Streamlit dashboard
├── conftest.py                         # Pytest sys.path setup
├── Dockerfile                          # Non-root container image
├── LICENSE
├── pyproject.toml
└── requirements.txt
```
