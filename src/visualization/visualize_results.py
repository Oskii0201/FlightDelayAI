"""Visual evaluation for FlightDelayAI (Mateusz's task).

Generates professional plots for the final presentation:
- Confusion Matrix Heatmaps
- ROC Curve Comparison
- Feature Importance Plots
"""

import json
import joblib
import matplotlib
matplotlib.use('Agg')  # Force non-interactive backend to avoid tkinter errors
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from scipy.sparse import load_npz
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports" / "figures"

# Set style
sns.set_theme(style="whitegrid")
plt.rcParams["figure.figsize"] = (10, 8)
plt.rcParams["font.size"] = 12

def log(message: str) -> None:
    print(f"[{pd.Timestamp.now().strftime('%H:%M:%S')}] {message}")

def load_data():
    log("Loading test data and feature names...")
    X_test = load_npz(DATA_DIR / "X_test.npz")
    y_test = pd.read_csv(DATA_DIR / "y_test.csv").squeeze("columns")
    with open(DATA_DIR / "feature_names.json", "r") as f:
        feature_names = json.load(f)
    return X_test, y_test, feature_names

def plot_confusion_matrices(models, X_test, y_test):
    log("Generating Confusion Matrix heatmaps...")
    for name, model in models.items():
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        
        plt.figure(figsize=(7, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title(f'Confusion Matrix: {name}')
        plt.ylabel('Actual Label (Delayed)')
        plt.xlabel('Predicted Label')
        
        safe_name = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        plt.savefig(REPORTS_DIR / f"cm_{safe_name}.png", bbox_inches='tight')
        plt.close()

def plot_combined_roc(models, X_test, y_test):
    log("Generating combined ROC Curve...")
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            auc = roc_auc_score(y_test, y_proba)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')
            
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guess')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Comparison of Models (ROC Curves)')
    plt.legend()
    plt.savefig(REPORTS_DIR / "roc_comparison.png", bbox_inches='tight')
    plt.close()

def plot_feature_importance(model, feature_names, model_name, top_n=15):
    log(f"Generating Feature Importance for {model_name}...")
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        return

    feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feat_imp = feat_imp.sort_values(by='Importance', ascending=False).head(top_n)

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feat_imp, palette='magma', hue='Feature', legend=False)
    plt.title(f'Top {top_n} Factors Influencing Delays ({model_name})')
    plt.tight_layout()
    
    safe_name = model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')
    plt.savefig(REPORTS_DIR / f"importance_{safe_name}.png", bbox_inches='tight')
    plt.close()

def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    X_test, y_test, feature_names = load_data()
    
    # Jakub's models
    model_paths = {
        "Logistic Regression": MODELS_DIR / "logistic_regression_baseline.pkl",
        "Random Forest (Baseline)": MODELS_DIR / "random_forest_baseline.pkl",
        "Random Forest (Tuned)": MODELS_DIR / "random_forest_tuned.pkl",
        "Gradient Boosting": MODELS_DIR / "gradient_boosting_baseline.pkl"
    }
    
    models = {}
    for name, path in model_paths.items():
        if path.exists():
            models[name] = joblib.load(path)
            log(f"Loaded {name}")
    
    if not models:
        log("No models found! Check FlightDelayAI/models folder.")
        return

    plot_confusion_matrices(models, X_test, y_test)
    plot_combined_roc(models, X_test, y_test)
    
    # Plot importance for all models
    for name, model in models.items():
        plot_feature_importance(model, feature_names, name)

    log("Visualization completed. Plots saved to reports/figures/")

if __name__ == "__main__":
    main()
