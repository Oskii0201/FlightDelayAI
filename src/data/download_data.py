"""Download Flight Delays dataset from Kaggle.

Requirements:
- Kaggle CLI installed (`pip install kaggle`)
- API token at `~/.kaggle/kaggle.json`
"""

from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET = "usdot/flight-delays"
ZIP_NAME = "flight-delays.zip"


def log(message: str) -> None:
    print(message)


def check_kaggle_config() -> bool:
    """Return True if Kaggle API token exists."""
    kaggle_config = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_config.exists():
        return True

    log("Missing Kaggle API token: ~/.kaggle/kaggle.json")
    log("Setup steps:")
    log("1. Log in to kaggle.com")
    log("2. Open Account -> API -> Create New API Token")
    log("3. Move downloaded kaggle.json to ~/.kaggle/kaggle.json")
    log("4. Run: chmod 600 ~/.kaggle/kaggle.json")
    return False


def download_dataset(data_dir: Path) -> bool:
    """Download dataset ZIP via Kaggle CLI."""
    cmd = ["C:\\Users\\Dzimi\\Downloads\\FlightDelayAI-main\\FlightDelayAI-main\\venv\\Scripts\\kaggle.exe", "datasets", "download", "-d", DATASET, "-p", str(data_dir)]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if result.stdout.strip():
            log(result.stdout.strip())
        return True
    except FileNotFoundError:
        log("Kaggle CLI not found. Install with: pip install kaggle")
        return False
    except subprocess.CalledProcessError as exc:
        stderr = exc.stderr.strip() if exc.stderr else str(exc)
        log(f"Download failed: {stderr}")
        return False


def extract_archive(data_dir: Path) -> bool:
    """Extract downloaded ZIP and remove archive file."""
    zip_file = data_dir / ZIP_NAME
    if not zip_file.exists():
        log(f"Archive not found after download: {zip_file}")
        return False

    try:
        with zipfile.ZipFile(zip_file, "r") as archive:
            archive.extractall(data_dir)
        zip_file.unlink()
        return True
    except (OSError, zipfile.BadZipFile) as exc:
        log(f"Archive extraction failed: {exc}")
        return False


def print_downloaded_files(data_dir: Path) -> None:
    """Print CSV files found in data directory."""
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        log("No CSV files found after extraction.")
        return

    log("Downloaded files:")
    for file in csv_files:
        size_mb = file.stat().st_size / (1024 * 1024)
        log(f"- {file.name} ({size_mb:.2f} MB)")


def download_kaggle_dataset() -> bool:
    """Download and extract Flight Delays dataset."""
    data_dir = PROJECT_ROOT / "data" / "raw"
    data_dir.mkdir(parents=True, exist_ok=True)

    log("=== Dataset download ===")
    log(f"Dataset: {DATASET}")
    log(f"Target directory: {data_dir}")

    if not check_kaggle_config():
        return False

    log("Downloading dataset...")
    if not download_dataset(data_dir):
        return False

    log("Extracting archive...")
    if not extract_archive(data_dir):
        return False

    print_downloaded_files(data_dir)
    log("Download completed successfully.")
    log("Next step: python src/data/eda.py")
    return True


if __name__ == "__main__":
    ok = download_kaggle_dataset()
    sys.exit(0 if ok else 1)
