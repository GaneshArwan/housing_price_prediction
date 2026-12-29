import os
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from src.config import config
from src.data_loader import apply_ordinal_encoding, fetch_ames_housing_data


def evaluate_and_plot():
    """Generate evaluation plots: permutation/RF feature importance, residuals, and correlation heatmap."""
    print("Loading test data and models...")
    try:
        X_test = pd.read_csv(os.path.join(config.paths.data_dir, "X_test.csv"))
        y_test = pd.read_csv(os.path.join(config.paths.data_dir, "y_test.csv")).squeeze()
        hgb_path = os.path.join(config.paths.model_dir, "hist_gradient_boosting.joblib")
        rf_path = os.path.join(config.paths.model_dir, "random_forest.joblib")
        primary_model = joblib.load(hgb_path) if os.path.exists(hgb_path) else joblib.load(rf_path)
        primary_label = "Gradient Boosting (log1p)" if os.path.exists(hgb_path) else "Random Forest"
    except FileNotFoundError:
        print("Required files not found. Run train.py first.")
        return

    # 1. Permutation Feature Importance on Holdout Test Split
    print("Generating Feature Importance Plot...")
    perm = permutation_importance(
        primary_model,
        X_test,
        y_test,
        n_repeats=5,
        random_state=config.model.random_state,
        scoring="neg_root_mean_squared_error",
    )
    importances = pd.Series(perm.importances_mean, index=X_test.columns).sort_values(ascending=False).head(20)

    plt.figure(figsize=(10, 8))
    sns.barplot(x=importances.values, y=importances.index, color="#0F766E")
    plt.title(f"Top 20 Holdout Permutation Importances ({primary_label})")
    plt.xlabel("RMSE Increase When Permuted ($)")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.reports_dir, "feature_importance.png"), dpi=150)
    plt.close()

    # 2. Residual Plot
    print("Generating Residual Plot...")
    preds = primary_model.predict(X_test)
    residuals = y_test - preds

    plt.figure(figsize=(10, 6))
    sns.scatterplot(x=preds, y=residuals, alpha=0.5, color="#0F766E")
    plt.axhline(y=0, color="#DC2626", linestyle="--", linewidth=1.2)
    plt.axvline(x=400000, color="#64748B", linestyle=":", linewidth=1.0, label="Luxury threshold ($400k)")
    plt.title(f"Residual Plot ({primary_label})")
    plt.xlabel("Predicted Sale Price ($)")
    plt.ylabel("Residual: Actual - Predicted ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.paths.reports_dir, "residual_plot.png"), dpi=150)
    plt.close()

    # 3. Correlation Heatmap (original numeric + ordinal-encoded quality features)
    print("Generating Correlation Heatmap...")
    df = apply_ordinal_encoding(fetch_ames_housing_data())
    numeric_df = df.select_dtypes(include=["number"])
    target_col = "SalePrice" if "SalePrice" in numeric_df.columns else (
        "Sale_Price" if "Sale_Price" in numeric_df.columns else None
    )

    if target_col:
        correlations = numeric_df.corr()[target_col].sort_values(ascending=False)
        top_corr_features = correlations.index[1:11]

        plt.figure(figsize=(10, 8))
        top_corr_matrix = numeric_df[[target_col] + list(top_corr_features)].corr()
        sns.heatmap(top_corr_matrix, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title(f"Correlation Heatmap (Top Numeric & Ordinal Features vs {target_col})")
        plt.tight_layout()
        plt.savefig(os.path.join(config.paths.reports_dir, "correlation_heatmap.png"), dpi=150)
        plt.close()
    else:
        print("Warning: Target column not found in dataset. Skipping heatmap.")

    print(f"All plots saved to {config.paths.reports_dir}/")


if __name__ == "__main__":
    evaluate_and_plot()
