import json
import os
import joblib
import numpy as np
import pandas as pd
from src.config import config
from src.guardrails import PredictionGuardrail

ALLOWED_MODELS = {"hist_gradient_boosting", "random_forest", "linear_regression"}


def load_model(model_name: str = "hist_gradient_boosting"):
    """Load a trained model from disk."""
    if model_name not in ALLOWED_MODELS:
        raise ValueError(
            f"Invalid model '{model_name}'. Allowed models: {sorted(ALLOWED_MODELS)}"
        )
    model_path = os.path.join(config.paths.model_dir, f"{model_name}.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model '{model_name}' not found at {model_path}. Run train.py first."
        )
    return joblib.load(model_path)


def _get_q80_log(model_name: str) -> float:
    """Load calibrated out-of-fold 80% log-residual quantile if available."""
    summary_path = os.path.join(config.paths.model_dir, "metrics_summary.json")
    if os.path.exists(summary_path):
        try:
            with open(summary_path, encoding="utf-8") as f:
                data = json.load(f)
            q80 = data.get("models", {}).get(model_name, {}).get("q80_log")
            if isinstance(q80, (int, float)) and np.isfinite(q80) and q80 > 0:
                return float(q80)
        except (OSError, ValueError):
            pass
    return 0.14


def predict(input_data: pd.DataFrame, model_name: str = "hist_gradient_boosting") -> list[float]:
    """Run guardrailed predictions on preprocessed input features."""
    model = load_model(model_name)
    raw_predictions = model.predict(input_data)

    validated = []
    for i, price in enumerate(raw_predictions):
        price_f = float(price)
        if PredictionGuardrail.validate_prediction(price_f):
            validated.append(price_f)
        else:
            print(f"Row {i}: prediction ${price_f:,.2f} failed guardrail — setting to NaN.")
            validated.append(float("nan"))

    return validated


def predict_with_interval(
    input_data: pd.DataFrame, model_name: str = "hist_gradient_boosting"
) -> list[dict]:
    """Return validated point predictions alongside calibrated 80% prediction intervals."""
    prices = predict(input_data, model_name=model_name)
    q80_log = _get_q80_log(model_name)
    results = []
    for price in prices:
        if not np.isfinite(price):
            results.append({"price": price, "lower_80": float("nan"), "upper_80": float("nan")})
            continue
        log_p = float(np.log1p(max(price, 0.0)))
        lower = float(np.expm1(max(0.0, log_p - q80_log)))
        upper = float(np.expm1(log_p + q80_log))
        results.append({"price": price, "lower_80": lower, "upper_80": upper})
    return results


if __name__ == "__main__":
    x_test_path = os.path.join(config.paths.data_dir, "X_test.csv")
    if not os.path.exists(x_test_path):
        print("No test data found. Run train.py first to generate X_test.csv.")
    else:
        X_test = pd.read_csv(x_test_path)
        predictions = predict(X_test)
        print(f"Generated {len(predictions)} predictions.")
        print(f"Sample (first 5): {[f'${p:,.2f}' for p in predictions[:5]]}")
