import json
import os
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from src.config import config
from src.data_loader import QUAL_10_MAP, fetch_ames_housing_data, preprocess_data
from src.guardrails import PredictionGuardrail
from src.predict import ALLOWED_MODELS, load_model, predict_with_interval
from src.train import train_models

st.set_page_config(
    page_title="Ames Housing Price Predictor",
    page_icon="🏠",
    layout="wide",
)

MODEL_OPTIONS = {
    "Gradient Boosting (Recommended)": "hist_gradient_boosting",
    "Random Forest": "random_forest",
    "Linear Regression (Baseline)": "linear_regression",
}

PRESETS = {
    "Median Ames Home": {
        "overall_qual": "Average",
        "overall_cond": "Average",
        "year_built": 1990,
        "year_remod": 2000,
        "gr_liv_area": 1500,
        "total_bsmt_sf": 1000,
        "lot_area": 10000,
        "first_flr_sf": 1100,
        "garage_area": 480,
        "full_bath": 1,
        "bedroom": 2,
        "garage_cars": 2,
        "fireplaces": 0,
        "totrms": 6,
    },
    "Starter Home": {
        "overall_qual": "Below_Average",
        "overall_cond": "Average",
        "year_built": 1962,
        "year_remod": 1975,
        "gr_liv_area": 1050,
        "total_bsmt_sf": 800,
        "lot_area": 7200,
        "first_flr_sf": 1050,
        "garage_area": 280,
        "full_bath": 1,
        "bedroom": 2,
        "garage_cars": 1,
        "fireplaces": 0,
        "totrms": 5,
    },
    "Luxury Custom Home": {
        "overall_qual": "Very_Excellent",
        "overall_cond": "Good",
        "year_built": 2008,
        "year_remod": 2009,
        "gr_liv_area": 3100,
        "total_bsmt_sf": 1900,
        "lot_area": 16500,
        "first_flr_sf": 1950,
        "garage_area": 860,
        "full_bath": 3,
        "bedroom": 4,
        "garage_cars": 3,
        "fireplaces": 2,
        "totrms": 10,
    },
}

QUALITY_LEVELS = list(QUAL_10_MAP.keys())


@st.cache_resource
def ensure_models():
    """Train baseline artifacts on first boot when missing (e.g., Streamlit Cloud)."""
    required = [
        os.path.join(config.paths.model_dir, f"{name}.joblib")
        for name in ALLOWED_MODELS
    ] + [os.path.join(config.paths.data_dir, "X_test.csv")]
    if all(os.path.exists(p) for p in required):
        return True
    train_models(run_cv=False, log_mlflow=False)
    return True


@st.cache_resource
def get_cached_model(name: str = "hist_gradient_boosting"):
    return load_model(name)


@st.cache_data
def load_dataset() -> pd.DataFrame:
    return fetch_ames_housing_data()


@st.cache_data
def get_training_columns() -> list[str] | None:
    x_test_path = os.path.join(config.paths.data_dir, "X_test.csv")
    if os.path.exists(x_test_path):
        return pd.read_csv(x_test_path, nrows=0).columns.tolist()
    return None


@st.cache_data
def load_metrics_summary() -> dict | None:
    summary_path = os.path.join(config.paths.model_dir, "metrics_summary.json")
    if not os.path.exists(summary_path):
        return None
    with open(summary_path, encoding="utf-8") as f:
        return json.load(f)


def _apply_preset():
    preset_name = st.session_state.get("preset_choice", "Median Ames Home")
    values = PRESETS.get(preset_name)
    if values:
        for k, v in values.items():
            st.session_state[k] = v


def _init_widget_state():
    for k, v in PRESETS["Median Ames Home"].items():
        if k not in st.session_state:
            st.session_state[k] = v


# --- Sidebar ---
st.sidebar.title("Ames Housing Predictor")
st.sidebar.caption("OLS, Random Forest, and Log-Target Gradient Boosting with 80% conformal intervals.")
st.sidebar.markdown("---")
page = st.sidebar.radio("Navigate", ["Predict", "Explore Data", "Model Performance"])

# --- Predict Page ---
if page == "Predict":
    st.title("Predict Housing Price")
    st.caption("Configure home attributes or load a preset scenario to estimate sale price and uncertainty range.")

    ensure_models()
    raw_df = load_dataset()
    training_cols = get_training_columns()

    ctrl_left, ctrl_right = st.columns([2, 1])
    with ctrl_left:
        model_choice = st.radio(
            "Select ML Model",
            list(MODEL_OPTIONS.keys()),
            horizontal=True,
        )
    with ctrl_right:
        st.selectbox(
            "Scenario Preset",
            list(PRESETS.keys()),
            key="preset_choice",
            on_change=_apply_preset,
        )

    _init_widget_state()
    model_name = MODEL_OPTIONS[model_choice]
    model = get_cached_model(model_name)

    if model is None or training_cols is None:
        st.error("Model or training columns missing. Run `python -m src.train` first.")
        st.stop()

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Quality & Age")
        overall_qual = st.selectbox(
            "Overall Quality",
            QUALITY_LEVELS,
            key="overall_qual",
            help="Overall material and finish rating (1 = Very Poor, 10 = Very Excellent).",
        )
        overall_cond = st.selectbox(
            "Overall Condition",
            QUALITY_LEVELS,
            key="overall_cond",
            help="Overall maintenance condition rating.",
        )
        year_built = st.slider("Year Built", 1872, 2010, key="year_built")
        year_remod = st.slider(
            "Year Remodeled",
            1950,
            2010,
            key="year_remod",
            help="Same as construction year if not remodeled.",
        )

    with col2:
        st.subheader("Size & Area")
        gr_liv_area = st.slider(
            "Above Ground Living Area (sqft)",
            300,
            5700,
            key="gr_liv_area",
            help="Excludes basement square footage.",
        )
        first_flr_sf = st.slider("First Floor Area (sqft)", 300, 4700, key="first_flr_sf")
        total_bsmt_sf = st.slider("Total Basement Area (sqft)", 0, 6200, key="total_bsmt_sf")
        lot_area = st.slider("Lot Area (sqft)", 1300, 50000, key="lot_area")
        garage_area = st.slider("Garage Area (sqft)", 0, 1500, key="garage_area")

    with col3:
        st.subheader("Rooms & Location")
        neighborhood = st.selectbox("Neighborhood", sorted(raw_df["Neighborhood"].unique().tolist()))
        full_bath = st.selectbox("Full Bathrooms", [0, 1, 2, 3, 4], key="full_bath")
        bedroom = st.selectbox("Bedrooms Above Ground", [0, 1, 2, 3, 4, 5, 6], key="bedroom")
        garage_cars = st.selectbox("Garage Car Capacity", [0, 1, 2, 3, 4, 5], key="garage_cars")
        fireplaces = st.selectbox("Fireplaces", [0, 1, 2, 3, 4], key="fireplaces")
        totrms = st.selectbox(
            "Total Rooms Above Ground",
            list(range(2, 16)),
            key="totrms",
            help="Excludes bathrooms.",
        )

    effective_remod = max(year_remod, year_built)
    effective_first_flr = min(first_flr_sf, gr_liv_area)
    if year_remod < year_built:
        st.info(f"Adjusted Year Remodeled to {effective_remod} to match Year Built.")
    if first_flr_sf > gr_liv_area:
        st.info(f"Capped First Floor Area at {effective_first_flr:,} sqft to stay within Above Ground Living Area.")

    st.markdown("---")

    if st.button("Predict Price", type="primary", use_container_width=True):
        input_row = {}
        for col in raw_df.columns:
            if col in ("Sale_Price", "SalePrice"):
                continue
            if not pd.api.types.is_numeric_dtype(raw_df[col]):
                input_row[col] = raw_df[col].mode()[0]
            else:
                input_row[col] = raw_df[col].median()

        input_row["Overall_Qual"] = overall_qual
        input_row["Overall_Cond"] = overall_cond
        input_row["Year_Built"] = year_built
        input_row["Year_Remod_Add"] = effective_remod
        input_row["Gr_Liv_Area"] = gr_liv_area
        input_row["Total_Bsmt_SF"] = total_bsmt_sf
        input_row["Lot_Area"] = lot_area
        input_row["First_Flr_SF"] = effective_first_flr
        input_row["Garage_Area"] = garage_area
        input_row["Garage_Cars"] = garage_cars
        input_row["Full_Bath"] = full_bath
        input_row["Bedroom_AbvGr"] = bedroom
        input_row["Fireplaces"] = fireplaces
        input_row["TotRms_AbvGrd"] = totrms
        input_row["Neighborhood"] = neighborhood

        with st.spinner("Calculating valuation and prediction interval..."):
            input_df = pd.DataFrame([input_row])
            input_df = preprocess_data(input_df, drop_first=False)
            input_df = input_df.reindex(columns=training_cols, fill_value=0)
            result = predict_with_interval(input_df, model_name=model_name)[0]

        prediction = result["price"]
        if PredictionGuardrail.validate_prediction(prediction):
            st.success(f"### Estimated Sale Price: ${prediction:,.0f}")

            nbhd_prices = raw_df[raw_df["Neighborhood"] == neighborhood]["Sale_Price"]
            nbhd_median = float(nbhd_prices.median())
            delta_pct = ((prediction - nbhd_median) / nbhd_median) * 100.0

            k1, k2, k3 = st.columns(3)
            k1.metric("80% Prediction Range", f"${result['lower_80']:,.0f} – ${result['upper_80']:,.0f}")
            k2.metric("Estimated Price / sqft", f"${prediction / gr_liv_area:,.0f}")
            k3.metric(f"{neighborhood} Median", f"${nbhd_median:,.0f}", f"{delta_pct:+.1f}%")

            fig_ctx, ax_ctx = plt.subplots(figsize=(9, 3.2))
            sns.histplot(nbhd_prices, bins=20, kde=len(nbhd_prices) >= 8, color="#94A3B8", ax=ax_ctx)
            ax_ctx.axvline(prediction, color="#0F766E", linestyle="--", linewidth=2, label=f"Estimate (${prediction:,.0f})")
            ax_ctx.axvline(nbhd_median, color="#334155", linestyle=":", linewidth=1.6, label=f"Neighborhood Median (${nbhd_median:,.0f})")
            ax_ctx.set_title(f"{neighborhood} Sale Price Distribution (n={len(nbhd_prices)})")
            ax_ctx.set_xlabel("Sale Price ($)")
            ax_ctx.set_ylabel("Homes")
            ax_ctx.legend()
            plt.tight_layout()
            st.pyplot(fig_ctx)
            plt.close()
        else:
            st.warning(
                f"Prediction of ${prediction:,.0f} failed guardrail validation. "
                "Adjust inputs closer to the Ames training distribution."
            )

# --- Explore Data Page ---
elif page == "Explore Data":
    st.title("Explore the Ames Housing Dataset")
    raw_df = load_dataset()
    raw_df = raw_df.assign(
        Overall_Qual_Score=raw_df["Overall_Qual"].map(QUAL_10_MAP).fillna(5).astype(int),
        Price_Per_Sqft=raw_df["Sale_Price"] / raw_df["Gr_Liv_Area"].clip(lower=1),
    )

    f_col1, f_col2 = st.columns([2, 1])
    with f_col1:
        all_neighborhoods = sorted(raw_df["Neighborhood"].unique().tolist())
        selected_neighborhoods = st.multiselect("Filter by Neighborhood(s)", all_neighborhoods, default=[])
    with f_col2:
        qual_range = st.slider("Overall Quality Score (1–10)", 1, 10, (1, 10))

    filtered_df = raw_df[
        (raw_df["Overall_Qual_Score"] >= qual_range[0])
        & (raw_df["Overall_Qual_Score"] <= qual_range[1])
    ]
    if selected_neighborhoods:
        filtered_df = filtered_df[filtered_df["Neighborhood"].isin(selected_neighborhoods)]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Showing Homes", f"{len(filtered_df):,}")
    if len(filtered_df) > 0:
        c2.metric("Median Price", f"${filtered_df['Sale_Price'].median():,.0f}")
        c3.metric("Median $/sqft", f"${filtered_df['Price_Per_Sqft'].median():,.0f}")
        c4.metric("Price Range", f"${filtered_df['Sale_Price'].min():,.0f} – ${filtered_df['Sale_Price'].max():,.0f}")
    else:
        c2.metric("Median Price", "—")
        c3.metric("Median $/sqft", "—")
        c4.metric("Price Range", "—")

    if len(filtered_df) > 0:
        st.subheader("Sale Price Distribution (Filtered)")
        fig, ax = plt.subplots(figsize=(10, 3.8))
        sns.histplot(filtered_df["Sale_Price"], bins=40, kde=len(filtered_df) >= 10, color="#0F766E", ax=ax)
        ax.set_xlabel("Sale Price ($)")
        ax.set_ylabel("Count")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    st.subheader("Median Price by Neighborhood")
    fig2, ax2 = plt.subplots(figsize=(12, 4.5))
    neighborhood_median = raw_df.groupby("Neighborhood")["Sale_Price"].median().sort_values(ascending=False)
    bar_colors = [
        "#0F766E" if (not selected_neighborhoods or n in selected_neighborhoods) else "#CBD5E1"
        for n in neighborhood_median.index
    ]
    ax2.bar(range(len(neighborhood_median)), neighborhood_median.values, color=bar_colors)
    ax2.set_xticks(range(len(neighborhood_median.index)))
    ax2.set_xticklabels(neighborhood_median.index, rotation=45, ha="right", fontsize=7.5)
    ax2.set_ylabel("Median Sale Price ($)")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close()

    st.subheader("Filtered Records Preview")
    st.dataframe(filtered_df.drop(columns=["Overall_Qual_Score", "Price_Per_Sqft"]).head(100), use_container_width=True)
    st.download_button(
        label="Download Filtered Data as CSV",
        data=filtered_df.drop(columns=["Overall_Qual_Score", "Price_Per_Sqft"]).to_csv(index=False).encode("utf-8"),
        file_name="ames_housing_filtered.csv",
        mime="text/csv",
        help="Download the currently filtered dataset as CSV.",
    )

# --- Model Performance Page ---
elif page == "Model Performance":
    st.title("Model Performance")
    ensure_models()
    summary = load_metrics_summary()

    if summary and "models" in summary:
        rows = []
        label_map = {
            "hist_gradient_boosting": "Gradient Boosting (log1p)",
            "random_forest": "Random Forest",
            "linear_regression": "Linear Regression (OLS)",
        }
        for key in ("hist_gradient_boosting", "random_forest", "linear_regression"):
            m = summary["models"].get(key)
            if not m:
                continue
            cv_str = (
                f"${m['cv_rmse_mean']:,.0f} ± ${m['cv_rmse_std']:,.0f}"
                if "cv_rmse_mean" in m
                else "—"
            )
            rows.append(
                {
                    "Model": label_map[key],
                    "Holdout RMSE": f"${m['rmse']:,.2f}",
                    "MAE": f"${m['mae']:,.2f}",
                    "R²": f"{m['r2']:.4f}",
                    "MAPE": f"{m['mape_pct']:.2f}%",
                    "5-Fold CV RMSE": cv_str,
                    "Standard (<$400k) RMSE": f"${m['std_rmse']:,.0f}",
                    "Luxury (>=$400k) RMSE": f"${m['lux_rmse']:,.0f}",
                }
            )
        st.subheader(f"Holdout & Cross-Validation Benchmarks (n={summary.get('n_test', 586)} test homes)")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    img_dir = config.paths.reports_dir
    col1, col2 = st.columns(2)
    heatmap_path = os.path.join(img_dir, "correlation_heatmap.png")
    importance_path = os.path.join(img_dir, "feature_importance.png")
    residual_path = os.path.join(img_dir, "residual_plot.png")

    with col1:
        if os.path.exists(heatmap_path):
            st.image(heatmap_path, caption="Correlation Heatmap (Numeric + Ordinal Features)", use_container_width=True)
        else:
            st.warning("Correlation heatmap not found. Run `python -m src.evaluate` first.")

    with col2:
        if os.path.exists(importance_path):
            st.image(importance_path, caption="Top 20 Holdout Permutation Importances", use_container_width=True)
        else:
            st.warning("Feature importance plot not found. Run `python -m src.evaluate` first.")

    if os.path.exists(residual_path):
        st.image(residual_path, caption="Residual Plot (Gradient Boosting log1p)", use_container_width=True)
    else:
        st.warning("Residual plot not found. Run `python -m src.evaluate` first.")

    report_path = os.path.join(img_dir, "Housing_Price_Prediction_Report.pdf")
    if os.path.exists(report_path):
        with open(report_path, "rb") as f:
            st.download_button(
                "Download IEEE PDF Report",
                f,
                file_name="Housing_Price_Prediction_Report.pdf",
                mime="application/pdf",
            )
