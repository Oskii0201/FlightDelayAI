"""Streamlit web application for FlightDelayAI demo.

Provides an interactive interface to predict flight delays using Jakub's tuned models.
"""

import streamlit as st
import pandas as pd
import joblib
import numpy as np
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"

st.set_page_config(
    page_title="FlightDelayAI - Predykcja Opóźnień",
    page_icon="✈️",
    layout="centered"
)

@st.cache_resource
def load_artifacts():
    """Load preprocessor and models once and cache them."""
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    
    # Load Jakub's models (.pkl files)
    model_files = {
        "Random Forest (Tuned)": MODELS_DIR / "random_forest_tuned.pkl",
        "Random Forest (Baseline)": MODELS_DIR / "random_forest_baseline.pkl",
        "Logistic Regression": MODELS_DIR / "logistic_regression_baseline.pkl",
        "Gradient Boosting": MODELS_DIR / "gradient_boosting_baseline.pkl",
    }
    
    models = {}
    for display_name, file_path in model_files.items():
        if file_path.exists():
            models[display_name] = joblib.load(file_path)
    
    return preprocessor, models

def main():
    st.title("✈️ FlightDelayAI")
    st.subheader("System Predykcji Opóźnień Lotów (USA)")
    st.markdown("---")

    try:
        preprocessor, models = load_artifacts()
    except Exception as e:
        st.error(f"Błąd podczas ładowania modeli: {e}")
        st.info("Upewnij się, że modele .pkl znajdują się w folderze models/.")
        return

    if not models:
        st.warning("Nie znaleziono wytrenowanych modeli w folderze models/.")
        return

    # Sidebar for model selection
    st.sidebar.header("Ustawienia Modelu")
    selected_model_name = st.sidebar.selectbox("Wybierz model do predykcji:", list(models.keys()))
    model = models[selected_model_name]

    st.markdown("### Wprowadź dane lotu")
    
    col1, col2 = st.columns(2)
    
    with col1:
        airline = st.text_input("Kod linii lotniczej (np. AA, DL, UA, WN):", "AA").upper()
        origin = st.text_input("Lotnisko wylotu (np. JFK, LAX, ORD):", "JFK").upper()
        destination = st.text_input("Lotnisko przylotu (np. LAX, SFO, MIA):", "LAX").upper()

    with col2:
        month = st.slider("Miesiąc:", 1, 12, 1)
        day_of_week = st.slider("Dzień tygodnia (1-Pn, 7-Nd):", 1, 7, 4)
        dep_time = st.number_input("Godzina odlotu (format HHMM, np. 1430):", min_value=0, max_value=2359, value=1500)
        distance = st.number_input("Dystans lotu (mile):", min_value=1, value=1000)

    st.markdown("---")
    
    if st.button("Przewiduj opóźnienie"):
        # Create input dataframe
        input_data = pd.DataFrame({
            'MONTH': [month],
            'DAY_OF_WEEK': [day_of_week],
            'AIRLINE': [airline],
            'ORIGIN_AIRPORT': [origin],
            'DESTINATION_AIRPORT': [destination],
            'SCHEDULED_DEPARTURE': [dep_time],
            'DISTANCE': [distance]
        })

        try:
            # Replicate feature engineering
            input_data["day_of_week"] = input_data["DAY_OF_WEEK"]
            input_data["month"] = input_data["MONTH"]
            input_data["quarter"] = ((input_data["month"] - 1) // 3) + 1
            input_data["departure_hour"] = (input_data["SCHEDULED_DEPARTURE"] // 100).astype(int)
            
            def categorize_time(hour: int) -> str:
                if 6 <= hour < 12: return "morning"
                if 12 <= hour < 18: return "afternoon"
                if 18 <= hour < 22: return "evening"
                return "night"
            
            input_data["departure_period"] = input_data["departure_hour"].apply(categorize_time)

            # Transform and Predict
            X_input = preprocessor.transform(input_data)
            prediction = model.predict(X_input)[0]
            probability = model.predict_proba(X_input)[0][1] if hasattr(model, "predict_proba") else None

            # Display Results
            if prediction == 1:
                st.error(f"### WYNIK: Lot prawdopodobnie będzie OPÓŹNIONY")
                if probability:
                    st.write(f"Prawdopodobieństwo opóźnienia: **{probability*100:.1f}%**")
            else:
                st.success("### WYNIK: Lot odbędzie się O CZASIE")
                if probability:
                    st.write(f"Prawdopodobieństwo braku opóźnienia: **{(1-probability)*100:.1f}%**")
            
            st.info(f"Predykcja wykonana przy użyciu modelu: **{selected_model_name}**")
            
        except Exception as e:
            st.error(f"Błąd podczas przetwarzania: {e}")
            st.warning("Upewnij się, że wpisane kody lotnisk i linii są poprawne.")

    st.markdown("---")
    st.caption("Projekt zespołowy SI DG - Akademia WSB")

if __name__ == "__main__":
    main()
