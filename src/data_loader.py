import os
import urllib.request
import pandas as pd
from src.config import config

QUAL_10_MAP = {
    "Very_Poor": 1,
    "Poor": 2,
    "Fair": 3,
    "Below_Average": 4,
    "Average": 5,
    "Above_Average": 6,
    "Good": 7,
    "Very_Good": 8,
    "Excellent": 9,
    "Very_Excellent": 10,
}

QUAL_5_MAP = {
    "Unknown": 0,
    "None": 0,
    "No_Basement": 0,
    "Poor": 1,
    "Fair": 2,
    "Typical": 3,
    "Good": 4,
    "Excellent": 5,
}

ORDINAL_SPECS = [
    ("Overall_Qual", QUAL_10_MAP, 5),
    ("Overall_Cond", QUAL_10_MAP, 5),
    ("Exter_Qual", QUAL_5_MAP, 3),
    ("Exter_Cond", QUAL_5_MAP, 3),
    ("Kitchen_Qual", QUAL_5_MAP, 3),
    ("Bsmt_Qual", QUAL_5_MAP, 3),
    ("Heating_QC", QUAL_5_MAP, 3),
]


def fetch_ames_housing_data() -> pd.DataFrame:
    """Download the Ames Housing Dataset if missing locally and return it as a DataFrame."""
    data_path = os.path.join(config.paths.data_dir, "ames_housing.csv")

    if not os.path.exists(data_path):
        print("Downloading Ames Housing Dataset...")
        url = "https://raw.githubusercontent.com/amueller/mglearn_course/master/data/ames_housing.csv"
        try:
            urllib.request.urlretrieve(url, data_path)  # nosec B310
            print("Download complete.")
        except Exception as e:
            print(f"Failed to download from primary mirror: {e}")
            openml_url = "https://www.openml.org/data/get_csv/20649135/phpOJxEM9"
            df = pd.read_csv(openml_url)
            df.to_csv(data_path, index=False)
    else:
        print("Dataset already exists locally.")

    return pd.read_csv(data_path)


def apply_ordinal_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Map ordered quality and condition text columns to integer scales."""
    encoded = df.copy()
    for col, mapping, default in ORDINAL_SPECS:
        if col in encoded.columns and not pd.api.types.is_numeric_dtype(encoded[col]):
            encoded[col] = encoded[col].map(mapping).fillna(default).astype(float)
    return encoded


def preprocess_data(df: pd.DataFrame, drop_first: bool = True) -> pd.DataFrame:
    """Preprocess the Ames Housing dataset for modeling."""
    processed = df.copy()

    cols_to_drop = ["Id", "PID", "Alley", "PoolQC", "Fence", "MiscFeature"]
    processed.drop(columns=[c for c in cols_to_drop if c in processed.columns], inplace=True)

    if "Sale_Price" in processed.columns:
        processed.rename(columns={"Sale_Price": "SalePrice"}, inplace=True)

    processed = apply_ordinal_encoding(processed)

    numeric_cols = processed.select_dtypes(include=["number"]).columns
    processed[numeric_cols] = processed[numeric_cols].fillna(processed[numeric_cols].median())

    cat_cols = processed.select_dtypes(exclude=["number"]).columns
    processed[cat_cols] = processed[cat_cols].fillna("Unknown")

    processed = pd.get_dummies(processed, columns=cat_cols, drop_first=drop_first)
    return processed


if __name__ == "__main__":
    df = fetch_ames_housing_data()
    print(f"Dataset shape: {df.shape}")
    processed_df = preprocess_data(df)
    print(f"Processed shape: {processed_df.shape}")
