"""Evaluate trained models for FlightDelayAI.

Responsibilities:
- load test data and trained models
- calculate classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- generate confusion matrices
- output comparison report
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


def log(message: str) -> None:
    print(message)


def load_test_data() -> tuple:
    """Load test features and target."""
    processed_dir = PROJECT_ROOT / "data" / "processed"
    log("Loading test data...")
    X_test = load_npz(processed_dir / "X_test.npz")
    y_test = pd.read_csv(processed_dir / "y_test.csv").squeeze("columns")
    return X_test, y_test


def load_models() -> dict:
    """Load trained models from disk."""
    models_dir = PROJECT_ROOT / "models"
    model_files = {
        "Logistic Regression": models_dir / "logistic_regression_baseline.pkl",
        "Random Forest": models_dir / "random_forest_baseline.pkl",
        "Gradient Boosting": models_dir / "gradient_boosting_baseline.pkl",
    }

    models = {}
    for name, path in model_files.items():
        if path.exists():
            models[name] = joblib.load(path)
            log(f"Loaded model: {name}")
        else:
            log(f"Warning: {name} not found at {path}")
    return models


def evaluate_model(name: str, model, X_test, y_test) -> dict:
    """Calculate metrics for a single model."""
    log(f"\n--- Evaluating {name} ---")
    
    # 1. Przewidywanie etykiet (0 lub 1)
    y_pred = model.predict(X_test)
    
    # 2. Przewidywanie prawdopodobieństw (potrzebne do ROC-AUC)
    # Klasa 1 (opóźniony) znajduje się w kolumnie o indeksie 1
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # 3. Obliczanie metryk
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y_test, y_pred_proba)
    }

    for metric_name, value in metrics.items():
        log(f"{metric_name}: {value:.4f}")

    # 4. Macierz błędów
    log("Confusion Matrix (TN, FP / FN, TP):")
    log(str(confusion_matrix(y_test, y_pred)))
    
    return metrics


def main() -> None:
    log("=== Model Evaluation ===")
    log(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")

    X_test, y_test = load_test_data()
    models = load_models()

    if not models:
        log("No models to evaluate. Exiting.")
        sys.exit(1)

    all_metrics = {}
    for name, model in models.items():
        all_metrics[name] = evaluate_model(name, model, X_test, y_test)

    # Generowanie końcowej tabeli porównawczej
    log("\n=== Final Model Comparison ===")
    summary_df = pd.DataFrame(all_metrics).T
    # Wyświetlamy tabelę z zaokrągleniem do 4 miejsc po przecinku
    log("\n" + summary_df.to_string(float_format=lambda x: f"{x:.4f}"))

    # Zapisanie wyników do pliku JSON w folderze reports
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = reports_dir / "model_metrics.json"
    
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=4)
    log(f"\nSaved metrics summary to {metrics_file.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()