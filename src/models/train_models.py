"""Train baseline models for FlightDelayAI.

Responsibilities:
- load processed data (sparse matrices and labels)
- evaluate baseline Logistic Regression using cross-validation
- train core models (Logistic Regression, Random Forest, Gradient Boosting)
- save trained models to disk for later evaluation/tuning
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


def log(message: str) -> None:
    print(message)


def load_processed_data() -> tuple:
    """Load sparse feature matrices and target arrays."""
    processed_dir = PROJECT_ROOT / "data" / "processed"
    
    log("Loading sparse feature matrices (.npz)...")
    X_train = load_npz(processed_dir / "X_train.npz")
    X_test = load_npz(processed_dir / "X_test.npz")
    
    log("Loading target vectors (.csv)...")
    y_train = pd.read_csv(processed_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze("columns")
    
    log(f"Data loaded. X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    return X_train, X_test, y_train, y_test


def perform_cross_validation(model, X_train, y_train) -> None:
    """Perform 5-fold cross-validation on the baseline model using F1 score."""
    log("Running 5-fold cross-validation for Logistic Regression (Baseline)...")
    
    # Używamy n_jobs=-1, aby wykorzystać wszystkie rdzenie procesora
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1', n_jobs=-1)
    
    log(f"CV F1 Scores: {cv_scores}")
    log(f"CV F1 Mean: {np.mean(cv_scores):.4f} (+/- {np.std(cv_scores) * 2:.4f})")


def train_and_save_models(X_train, y_train) -> None:
    """Initialize, train, and save all defined models."""
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Inicjalizacja modeli z domyślnymi parametrami (ustawiamy class_weight ze względu na niezbalansowanie klas)
    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42, n_jobs=-1),
        "gradient_boosting": GradientBoostingClassifier(n_estimators=100, random_state=42)
    }

    # Wykonanie walidacji krzyżowej dla modelu bazowego
    perform_cross_validation(models["logistic_regression"], X_train, y_train)

    # Trenowanie wszystkich modeli
    for name, model in models.items():
        log(f"Training {name}...")
        model.fit(X_train, y_train)
        
        # Zapis modelu na dysku
        model_path = models_dir / f"{name}_baseline.pkl"
        joblib.dump(model, model_path)
        log(f"Saved {name} to {model_path.relative_to(PROJECT_ROOT)}")


def main() -> None:
    log("=== Model Training ===")
    log(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")

    X_train, X_test, y_train, y_test = load_processed_data()
    train_and_save_models(X_train, y_train)
    
    log("Model training completed successfully.")


if __name__ == "__main__":
    main()