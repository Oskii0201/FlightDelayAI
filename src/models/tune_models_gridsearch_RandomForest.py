"""Hyperparameter tuning for FlightDelayAI.

Responsibilities:
- load processed training data
- define parameter grid for Random Forest
- perform GridSearchCV to find optimal parameters
- save the optimized model
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
from scipy.sparse import load_npz
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


def log(message: str) -> None:
    print(message)


def load_training_data() -> tuple:
    """Load sparse feature matrices and target array for training."""
    processed_dir = PROJECT_ROOT / "data" / "processed"
    log("Loading training data for tuning...")
    X_train = load_npz(processed_dir / "X_train.npz")
    y_train = pd.read_csv(processed_dir / "y_train.csv").squeeze("columns")
    return X_train, y_train


def tune_random_forest(X_train, y_train):
    """Run GridSearchCV to find the best hyperparameters for Random Forest."""
    log("\n--- Starting Hyperparameter Tuning for Random Forest ---")
    
    # 1. Definiujemy "siatkę" parametrów do przetestowania
    # Celowo trzymamy ją małą, aby komputer nie liczył tego przez tydzień!
    param_grid = {
        'n_estimators': [100, 200],       # Liczba "drzew" w lesie
        'max_depth': [10, 20, None],      # Jak głęboko drzewo może rosnąć
        'min_samples_split': [2, 10]      # Minimalna liczba próbek do podziału gałęzi
    }
    
    # 2. Inicjalizujemy model bazowy
    rf_base = RandomForestClassifier(class_weight='balanced', random_state=42, n_jobs=-1)
    
    # 3. Konfigurujemy GridSearchCV
    # Używamy metryki ROC-AUC jako sędziego, cv=3 (3-krotna walidacja krzyżowa dla oszczędności czasu)
    grid_search = GridSearchCV(
        estimator=rf_base,
        param_grid=param_grid,
        scoring='roc_auc', 
        cv=3,
        verbose=2 # Verbose=2 sprawia, że w konsoli będziesz widział postęp (paski ładowania)
    )
    
    # 4. Uruchamiamy proces - UWAGA: to może potrwać dłuższą chwilę!
    log("Fitting GridSearchCV... (Grab a coffee, this might take a few minutes)")
    grid_search.fit(X_train, y_train)
    
    log("\n--- Tuning Completed ---")
    log(f"Best Parameters: {grid_search.best_params_}")
    log(f"Best ROC-AUC Score from CV: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def main() -> None:
    log("=== Model Tuning ===")
    log(f"Timestamp: {datetime.now().isoformat(timespec='seconds')}")

    X_train, y_train = load_training_data()
    
    best_rf_model = tune_random_forest(X_train, y_train)
    
    # Zapisujemy nasz nowy, ulepszony model
    models_dir = PROJECT_ROOT / "models"
    output_path = models_dir / "random_forest_tuned.pkl"
    joblib.dump(best_rf_model, output_path)
    
    log(f"\nSaved optimized model to {output_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()