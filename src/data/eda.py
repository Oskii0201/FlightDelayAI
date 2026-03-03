"""Exploratory Data Analysis (EDA) for FlightDelayAI.

Responsibilities:
- sample and inspect data
- report missing values
- analyze delay distribution
- export basic figures to reports/figures
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))

SAMPLE_SIZE = 100_000
DELAY_THRESHOLD = 15
CHUNK_SIZE = 200_000

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 6)
plt.rcParams["font.size"] = 10


def log(message: str) -> None:
    print(message)


def count_data_rows(csv_path: Path) -> int:
    """Count data rows in CSV without loading the file into memory."""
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


def load_data() -> pd.DataFrame:
    """Load flights CSV and take a reproducible random sample for EDA."""
    data_dir = PROJECT_ROOT / "data" / "raw"
    csv_files = list(data_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("No CSV files found in data/raw. Run download_data.py first.")

    flights_file = next((f for f in csv_files if "flight" in f.name.lower()), csv_files[0])
    log(f"Loading EDA sample from {flights_file.name}")

    dtype_map = {
        "ORIGIN_AIRPORT": "string",
        "DESTINATION_AIRPORT": "string",
        "AIRLINE": "string",
        "TAIL_NUMBER": "string",
    }
    df = sample_csv_rows(flights_file, SAMPLE_SIZE, dtype_map)

    log(f"EDA sample shape: {df.shape}")
    return df


def basic_statistics(df: pd.DataFrame) -> None:
    """Print concise dataset summary."""
    dtype_summary = df.dtypes.value_counts().to_dict()
    log(f"Rows: {df.shape[0]:,}, columns: {df.shape[1]}")
    log(f"Dtypes: {dtype_summary}")


def analyze_missing_values(df: pd.DataFrame) -> None:
    """Analyze missing values and save chart if present."""
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    missing_df = (
        pd.DataFrame({"column": missing.index, "missing": missing.values, "pct": missing_pct.values})
        .query("missing > 0")
        .sort_values("missing", ascending=False)
    )

    if missing_df.empty:
        log("Missing values: none")
        return

    log(f"Columns with missing values: {len(missing_df)}")
    log(f"Top missing columns: {missing_df.head(5)['column'].tolist()}")

    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    missing_df.head(15).plot(x="column", y="pct", kind="barh", ax=ax, color="salmon")
    ax.set_xlabel("Percent missing")
    ax.set_title("Missing values by column (top 15)")
    plt.tight_layout()
    plt.savefig(figures_dir / "01_missing_values.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_delay_distribution(df: pd.DataFrame) -> None:
    """Analyze delay distribution and save plots."""
    delay_col = next(
        (c for c in ["ARRIVAL_DELAY", "ARR_DELAY", "DEPARTURE_DELAY", "DEP_DELAY"] if c in df.columns),
        None,
    )
    if delay_col is None:
        log("No delay column found for distribution analysis")
        return

    delays = df[delay_col].dropna()
    delayed_ratio = (delays > DELAY_THRESHOLD).mean()
    log(f"Delay column used: {delay_col}")
    log(f"Delayed ratio (> {DELAY_THRESHOLD} min): {delayed_ratio:.2%}")

    figures_dir = PROJECT_ROOT / "reports" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    plot_delays = delays[delays.between(-60, 240)]
    axes[0].hist(plot_delays, bins=100, color="steelblue", edgecolor="black", alpha=0.7)
    axes[0].axvline(DELAY_THRESHOLD, color="red", linestyle="--", linewidth=2)
    axes[0].set_xlabel("Delay (minutes)")
    axes[0].set_ylabel("Flights")
    axes[0].set_title("Delay distribution")

    on_time = int((delays <= DELAY_THRESHOLD).sum())
    delayed = int((delays > DELAY_THRESHOLD).sum())
    axes[1].pie([on_time, delayed], labels=["On time", "Delayed"], autopct="%1.1f%%", startangle=90)
    axes[1].set_title("Class balance")

    axes[2].boxplot(plot_delays, vert=True, patch_artist=True)
    axes[2].axhline(DELAY_THRESHOLD, color="red", linestyle="--", linewidth=2)
    axes[2].set_ylabel("Delay (minutes)")
    axes[2].set_title("Delay box plot")

    plt.tight_layout()
    plt.savefig(figures_dir / "02_delay_distribution.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def analyze_key_features(df: pd.DataFrame) -> None:
    """Print top categories for core categorical columns."""
    for col in ["AIRLINE", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT"]:
        if col in df.columns:
            top_values = df[col].value_counts().head(5).to_dict()
            log(f"Top {col}: {top_values}")


def main() -> None:
    log("=== EDA ===")
    log(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")

    df = load_data()
    basic_statistics(df)
    analyze_missing_values(df)
    analyze_delay_distribution(df)
    analyze_key_features(df)

    log("EDA completed successfully.")


if __name__ == "__main__":
    main()
