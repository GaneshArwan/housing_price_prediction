import json
import os
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, train_test_split
from src.config import config
from src.data_loader import fetch_ames_housing_data, preprocess_data
from src.format_utils import format_rmse


def _build_models() -> dict:
    """Instantiate candidate regression estimators from global config."""
    return {
        "linear_regression": LinearRegression(),
        "random_forest": RandomForestRegressor(
            n_estimators=config.model.rf_n_estimators,
            max_depth=config.model.rf_max_depth,
            random_state=config.model.random_state,
        ),
        "hist_gradient_boosting": TransformedTargetRegressor(
            regressor=HistGradientBoostingRegressor(
                max_iter=config.model.hgb_max_iter,
                learning_rate=config.model.hgb_learning_rate,
                max_depth=config.model.hgb_max_depth,
                random_state=config.model.random_state,
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
    }


def compute_split_metrics(y_true, preds: np.ndarray, median_price: float) -> dict:
    """Compute overall and stratified standard/luxury metrics on a holdout split."""
    residuals = y_true - preds
    rmse = float(root_mean_squared_error(y_true, preds))
    std_mask = y_true < 400000
    lux_mask = y_true >= 400000
    std_rmse = float(root_mean_squared_error(y_true[std_mask], preds[std_mask]))
    lux_rmse = float(root_mean_squared_error(y_true[lux_mask], preds[lux_mask]))
    return {
        "rmse": rmse,
        "rel_rmse_pct": (rmse / median_price) * 100.0,
        "mae": float(mean_absolute_error(y_true, preds)),
        "r2": float(r2_score(y_true, preds)),
        "mape_pct": float(mean_absolute_percentage_error(y_true, preds) * 100.0),
        "res_mean": float(residuals.mean()),
        "res_std": float(residuals.std()),
        "max_abs_err": float(np.abs(residuals).max()),
        "std_rmse": std_rmse,
        "lux_rmse": lux_rmse,
        "lux_ratio": lux_rmse / std_rmse,
    }


def _cross_validate_model(estimator, X, y, n_splits: int = 5) -> dict:
    """Run K-fold CV to estimate out-of-sample RMSE stability and 80% log-conformal radius."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=config.model.random_state)
    fold_rmses = []
    oof_preds = np.zeros(len(y), dtype=float)
    for train_idx, val_idx in kf.split(X):
        model_cv = clone(estimator)
        model_cv.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds = model_cv.predict(X.iloc[val_idx])
        oof_preds[val_idx] = preds
        fold_rmses.append(float(root_mean_squared_error(y.iloc[val_idx], preds)))

    clipped_oof = np.clip(oof_preds, 1.0, None)
    log_abs_res = np.abs(np.log1p(y.to_numpy()) - np.log1p(clipped_oof))
    q80_log = float(np.quantile(log_abs_res, 0.80))
    lower = np.expm1(np.maximum(0.0, np.log1p(clipped_oof) - q80_log))
    upper = np.expm1(np.log1p(clipped_oof) + q80_log)
    oof_coverage = float(np.mean((y.to_numpy() >= lower) & (y.to_numpy() <= upper)))
    return {
        "cv_rmse_mean": float(np.mean(fold_rmses)),
        "cv_rmse_std": float(np.std(fold_rmses)),
        "q80_log": q80_log,
        "oof_80_coverage": oof_coverage,
    }


def train_models(run_cv: bool = True, log_mlflow: bool = True) -> dict:
    """Train Linear Regression, Random Forest, and HistGradientBoosting models."""
    print("Fetching and preprocessing data...")
    df = fetch_ames_housing_data()
    processed_df = preprocess_data(df)
    median_price = float(df["Sale_Price"].median())

    X = processed_df.drop(columns=["SalePrice"])
    y = processed_df["SalePrice"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.model.test_size, random_state=config.model.random_state
    )

    models = _build_models()
    summary: dict = {
        "n_raw_rows": int(df.shape[0]),
        "n_raw_cols": int(df.shape[1]),
        "n_features": int(X.shape[1]),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": {},
    }

    config.create_dirs()

    def _fit_and_record(use_mlflow: bool):
        for name, est in models.items():
            print(f"Training {name}...")
            est.fit(X_train, y_train)
            preds = est.predict(X_test)
            metrics = compute_split_metrics(y_test, preds, median_price)
            print(f"{name} {format_rmse(metrics['rmse'])} | R2={metrics['r2']:.4f}")

            if run_cv:
                cv_info = _cross_validate_model(est, X, y)
                metrics.update(cv_info)

            summary["models"][name] = metrics
            joblib.dump(est, os.path.join(config.paths.model_dir, f"{name}.joblib"))

            if use_mlflow:
                mlflow.log_metric(f"{name}_rmse", metrics["rmse"])
                mlflow.log_metric(f"{name}_r2", metrics["r2"])
                mlflow.sklearn.log_model(est, f"{name}_model")

    if log_mlflow:
        mlflow.set_experiment("Housing_Price_Prediction")
        with mlflow.start_run():
            mlflow.log_param("random_state", config.model.random_state)
            mlflow.log_param("test_size", config.model.test_size)
            mlflow.log_param("rf_n_estimators", config.model.rf_n_estimators)
            mlflow.log_param("hgb_max_iter", config.model.hgb_max_iter)
            mlflow.log_param("hgb_learning_rate", config.model.hgb_learning_rate)
            mlflow.log_param("hgb_max_depth", config.model.hgb_max_depth)
            _fit_and_record(use_mlflow=True)
    else:
        _fit_and_record(use_mlflow=False)

    X_test.to_csv(os.path.join(config.paths.data_dir, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(config.paths.data_dir, "y_test.csv"), index=False)
    with open(os.path.join(config.paths.model_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Models, metrics summary, and test data saved successfully.")
    return summary


if __name__ == "__main__":
    train_models()
