"""Data preprocessing for FlightDelayAI.

Responsibilities:
- load raw data
- random sampling for academic-scale experiments
- clean critical missing values and duplicates
- create binary target Delayed (>15 min)
- select relevant columns and save interim dataset
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

SAMPLE_SIZE = 500_000
DELAY_THRESHOLD = 15
CHUNK_SIZE = 200_000


def log(message: str) -> None:
    print(message)


def count_data_rows(csv_path: Path) -> int:
    """Count data rows in CSV without loading it into memory."""
    with csv_path.open("r", encoding="utf-8", errors="ignore") as f:
        total = sum(1 for _ in f) - 1
    return max(total, 0)


def sample_csv_rows(csv_path: Path, sample_size: int, dtype_map: dict[str, str]) -> pd.DataFrame:
    """Sample rows from large CSV using chunked proportional sampling."""
    total_rows = count_data_rows(csv_path)
    if total_rows <= sample_size:
        df = pd.read_csv(csv_path, dtype=dtype_map, low_memory=False)
        log(f"Loaded full dataset ({total_rows:,} rows)")
        return df

    remaining_rows = total_rows
    remaining_sample = sample_size
    chunks = []

    for i, chunk in enumerate(pd.read_csv(csv_path, dtype=dtype_map, low_memory=False, chunksize=CHUNK_SIZE)):
        chunk_rows = len(chunk)
        if remaining_sample <= 0:
            break

        if remaining_rows == chunk_rows:
            take = remaining_sample
        else:
            take = int(round(chunk_rows * remaining_sample / remaining_rows))
            take = min(max(take, 0), chunk_rows, remaining_sample)

        if take > 0:
            chunks.append(chunk.sample(n=take, random_state=42 + i))
            remaining_sample -= take

        remaining_rows -= chunk_rows

    sampled_df = pd.concat(chunks, ignore_index=True)
    if len(sampled_df) > sample_size:
        sampled_df = sampled_df.sample(n=sample_size, random_state=42).reset_index(drop=True)
    else:
        sampled_df = sampled_df.reset_index(drop=True)

    log(f"Sampled {len(sampled_df):,} rows from {total_rows:,}")
    return sampled_df


def load_raw_data() -> pd.DataFrame:
    """Load flights file and draw a reproducible random sample."""
    data_dir = PROJECT_ROOT / "data" / "raw"
    csv_files = list(data_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV files found in data/raw. Run download_data.py first.")

    flights_file = next((f for f in csv_files if "flight" in f.name.lower()), csv_files[0])
    log(f"Loading raw data from {flights_file.name}")

    dtype_map = {
        "ORIGIN_AIRPORT": "string",
        "DESTINATION_AIRPORT": "string",
        "AIRLINE": "string",
        "TAIL_NUMBER": "string",
    }
    df = sample_csv_rows(flights_file, SAMPLE_SIZE, dtype_map)

    log(f"Loaded shape: {df.shape}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values in critical columns and remove duplicates."""
    initial_rows = len(df)

    key_columns = [
        "ARRIVAL_DELAY",
        "DEPARTURE_TIME",
        "AIRLINE",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
    ]
    key_columns = [col for col in key_columns if col in df.columns]

    df = df.dropna(subset=key_columns, how="any")
    df = df.drop_duplicates()

    removed = initial_rows - len(df)
    log(f"Cleaning completed: removed {removed:,} rows ({removed / initial_rows:.2%})")
    return df


def create_target_variable(df: pd.DataFrame) -> pd.DataFrame:
    """Create Delayed target (1 if delay > 15 min, else 0)."""
    delay_col = next(
        (c for c in ["ARRIVAL_DELAY", "ARR_DELAY", "DEPARTURE_DELAY", "DEP_DELAY"] if c in df.columns),
        None,
    )
    if delay_col is None:
        raise ValueError("No delay column found.")

    df["Delayed"] = (df[delay_col] > DELAY_THRESHOLD).astype(int)
    positive_rate = df["Delayed"].mean()
    log(f"Target created from {delay_col}. Positive class ratio: {positive_rate:.2%}")
    return df


def select_relevant_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only model-relevant columns for downstream feature engineering."""
    possible_columns = {
        "temporal": ["MONTH", "DAY", "DAY_OF_WEEK", "YEAR", "DATE"],
        "time": ["SCHEDULED_DEPARTURE", "DEPARTURE_TIME", "SCHEDULED_ARRIVAL", "ARRIVAL_TIME"],
        "location": ["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"],
        "airline": ["AIRLINE"],
        "flight": ["FLIGHT_NUMBER", "TAIL_NUMBER"],
        "distance": ["DISTANCE"],
        "target": ["Delayed"],
    }

    selected = []
    for cols in possible_columns.values():
        selected.extend([c for c in cols if c in df.columns])

    if not selected:
        raise ValueError("No relevant columns found after preprocessing.")

    df_clean = df[selected].copy()
    log(f"Column selection completed: {len(df.columns)} -> {len(df_clean.columns)}")
    return df_clean


def save_interim_data(df: pd.DataFrame) -> Path:
    """Save cleaned data to data/interim."""
    interim_dir = PROJECT_ROOT / "data" / "interim"
    interim_dir.mkdir(parents=True, exist_ok=True)

    output_file = interim_dir / "flights_cleaned.csv"
    df.to_csv(output_file, index=False)

    size_mb = output_file.stat().st_size / (1024 * 1024)
    log(f"Saved interim dataset: {output_file} ({size_mb:.2f} MB)")
    return output_file


def main() -> None:
    log("=== Data preprocessing ===")
    log(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")

    df = load_raw_data()
    df = clean_data(df)
    df = create_target_variable(df)
    df = select_relevant_columns(df)
    output_file = save_interim_data(df)

    log("Preprocessing completed successfully.")
    log(f"Output file: {output_file}")


if __name__ == "__main__":
    main()
