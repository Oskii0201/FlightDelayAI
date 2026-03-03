"""Feature engineering for FlightDelayAI.

Design goals:
- keep pipeline leakage-safe
- fit all transformations on train split only
- export sparse matrices and a reusable preprocessor artifact
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse import save_npz
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


def log(message: str) -> None:
    print(message)


def load_cleaned_data() -> pd.DataFrame:
    """Load cleaned interim data."""
    input_file = PROJECT_ROOT / "data" / "interim" / "flights_cleaned.csv"
    if not input_file.exists():
        raise FileNotFoundError("Missing data/interim/flights_cleaned.csv. Run preprocessing first.")

    df = pd.read_csv(input_file)
    log(f"Loaded cleaned data: {df.shape}")
    return df


def extract_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create temporal features required by models."""
    if "DAY_OF_WEEK" not in df.columns and "DATE" in df.columns:
        df["DATE"] = pd.to_datetime(df["DATE"])
        df["day_of_week"] = df["DATE"].dt.dayofweek
    elif "DAY_OF_WEEK" in df.columns:
        df["day_of_week"] = df["DAY_OF_WEEK"]

    if "MONTH" not in df.columns and "DATE" in df.columns:
        if df["DATE"].dtype == "object":
            df["DATE"] = pd.to_datetime(df["DATE"])
        df["month"] = df["DATE"].dt.month
    elif "MONTH" in df.columns:
        df["month"] = df["MONTH"]

    if "month" in df.columns:
        df["quarter"] = ((df["month"] - 1) // 3) + 1

    return df


def transform_departure_time(df: pd.DataFrame) -> pd.DataFrame:
    """Convert departure time into hour and period-of-day features."""
    time_col = next((c for c in ["SCHEDULED_DEPARTURE", "DEPARTURE_TIME", "DEP_TIME"] if c in df.columns), None)
    if time_col is None:
        raise ValueError("No departure time column found.")

    df[time_col] = pd.to_numeric(df[time_col], errors="coerce")
    df["departure_hour"] = (df[time_col] // 100).fillna(0).astype(int)

    def categorize_time(hour: int) -> str:
        if 6 <= hour < 12:
            return "morning"
        if 12 <= hour < 18:
            return "afternoon"
        if 18 <= hour < 22:
            return "evening"
        return "night"

    df["departure_period"] = df["departure_hour"].apply(categorize_time)
    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select feature columns and target, then drop rows with missing values."""
    if "Delayed" not in df.columns:
        raise ValueError("Missing target column 'Delayed'.")

    numeric_candidates = ["DISTANCE", "departure_hour", "day_of_week", "month", "quarter"]
    categorical_candidates = ["AIRLINE", "departure_period", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]
    feature_cols = [c for c in numeric_candidates + categorical_candidates if c in df.columns]

    if not feature_cols:
        raise ValueError("No feature columns available for model input.")

    df_final = df[feature_cols + ["Delayed"]].dropna().copy()
    log(f"Prepared feature frame: {df_final.shape}")
    return df_final


def split_train_test(df: pd.DataFrame):
    """Split features and target into train/test."""
    X = df.drop("Delayed", axis=1)
    y = df["Delayed"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    log(f"Split done: train={X_train.shape}, test={X_test.shape}")
    log(f"Class ratio train={y_train.mean():.2%}, test={y_test.mean():.2%}")
    return X_train, X_test, y_train, y_test


def build_preprocessor(X_train: pd.DataFrame):
    """Fit preprocessor on train only."""
    numeric_cols = [c for c in ["DISTANCE", "departure_hour", "day_of_week", "month", "quarter"] if c in X_train.columns]
    categorical_cols = [c for c in ["AIRLINE", "departure_period", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"] if c in X_train.columns]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32),
                categorical_cols,
            ),
        ],
        remainder="drop",
        sparse_threshold=1.0,
    )
    preprocessor.fit(X_train)

    feature_names = preprocessor.get_feature_names_out().tolist()
    log(f"Preprocessor fitted. Feature count={len(feature_names)}")
    return preprocessor, feature_names


def transform_datasets(preprocessor, X_train: pd.DataFrame, X_test: pd.DataFrame):
    """Transform train and test matrices."""
    X_train_t = preprocessor.transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    if not sp.issparse(X_train_t):
        X_train_t = sp.csr_matrix(X_train_t)
    else:
        X_train_t = X_train_t.tocsr()

    if not sp.issparse(X_test_t):
        X_test_t = sp.csr_matrix(X_test_t)
    else:
        X_test_t = X_test_t.tocsr()

    X_train_t = X_train_t.astype(np.float32)
    X_test_t = X_test_t.astype(np.float32)

    log(f"Transformed matrices: train={X_train_t.shape}, test={X_test_t.shape}")
    return X_train_t, X_test_t


def save_artifacts(preprocessor, feature_names, X_train_t, X_test_t, y_train, y_test) -> Path:
    """Save processed matrices, labels, metadata and fitted preprocessor."""
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    x_train_file = processed_dir / "X_train.npz"
    x_test_file = processed_dir / "X_test.npz"
    y_train_file = processed_dir / "y_train.csv"
    y_test_file = processed_dir / "y_test.csv"
    feature_names_file = processed_dir / "feature_names.json"
    metadata_file = processed_dir / "dataset_metadata.json"
    preprocessor_file = models_dir / "preprocessor.pkl"

    for legacy_file in [processed_dir / "X_train.csv", processed_dir / "X_test.csv"]:
        if legacy_file.exists():
            legacy_file.unlink()

    for legacy_model in [
        models_dir / "scaler.pkl",
        models_dir / "origin_airport_encoder.pkl",
        models_dir / "destination_airport_encoder.pkl",
    ]:
        if legacy_model.exists():
            legacy_model.unlink()

    save_npz(x_train_file, X_train_t)
    save_npz(x_test_file, X_test_t)
    y_train.to_csv(y_train_file, index=False, header=True)
    y_test.to_csv(y_test_file, index=False, header=True)
    joblib.dump(preprocessor, preprocessor_file)

    with feature_names_file.open("w", encoding="utf-8") as f:
        json.dump(feature_names, f, ensure_ascii=True, indent=2)

    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "x_train_shape": list(X_train_t.shape),
        "x_test_shape": list(X_test_t.shape),
        "y_train_shape": list(y_train.shape),
        "y_test_shape": list(y_test.shape),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "n_features": len(feature_names),
        "feature_file": "feature_names.json",
        "preprocessor_file": str(preprocessor_file.relative_to(PROJECT_ROOT)),
    }
    with metadata_file.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=True, indent=2)

    log("Artifacts saved to data/processed and models/")
    return processed_dir


def main() -> None:
    log("=== Feature engineering ===")
    log(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")

    df = load_cleaned_data()
    df = extract_temporal_features(df)
    df = transform_departure_time(df)
    df = prepare_features(df)

    X_train, X_test, y_train, y_test = split_train_test(df)
    preprocessor, feature_names = build_preprocessor(X_train)
    X_train_t, X_test_t = transform_datasets(preprocessor, X_train, X_test)
    output_dir = save_artifacts(preprocessor, feature_names, X_train_t, X_test_t, y_train, y_test)

    log(f"Feature engineering completed. Output dir: {output_dir}")


if __name__ == "__main__":
    main()
