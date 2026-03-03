# FlightDelayAI - System Predykcji Opóźnień Lotów

Projekt zespołowy SI DG - Akademia WSB

## Zespół

- **Oskar Dybaś** - EDA, preprocessing, feature engineering
- **Jakub Duma** - Implementacja modeli, tuning, walidacja
- **Mateusz Gajda** - Ewaluacja, metryki, wizualizacje, raport

## Opis Projektu

System sztucznej inteligencji przewidujący opóźnienia lotów (>15 min) na podstawie danych historycznych z USA.

**Problem badawczy**: Czy na podstawie dostępnych danych historycznych możliwe jest skuteczne przewidywanie opóźnień przy użyciu klasycznych algorytmów ML?

## Dataset

- **Źródło**: [Kaggle Flight Delays Dataset](https://www.kaggle.com/datasets/usdot/flight-delays)
- **Typ**: Klasyfikacja binarna (opóźniony/nie opóźniony)
- **Próg**: 15 minut
- **Split**: 80% train / 20% test + 5-fold CV

## Instalacja

```bash
# Stwórz wirtualne środowisko
python -m venv venv
source venv/bin/activate  # macOS/Linux
# lub venv\Scripts\activate  # Windows

# Zainstaluj zależności
pip install -r requirements.txt
```

## Konfiguracja Kaggle API

```bash
# Umieść kaggle.json w ~/.kaggle/
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

## Uruchomienie Projektu

### 1. Pobranie Danych
```bash
python src/data/download_data.py
```

### 2. Eksploracyjna Analiza Danych (EDA)
```bash
python src/data/eda.py
```

### 3. Preprocessing
```bash
python src/data/preprocessing.py
```

### 4. Feature Engineering
```bash
python src/features/build_features.py
```

### 5. Trening / Ewaluacja Modeli

Skrypty modelowania są realizowane przez pozostałych członków zespołu (zgodnie z podziałem ról)
i nie są jeszcze częścią tego repozytorium.

## Artefakty po Feature Engineering

Po uruchomieniu `python src/features/build_features.py` powstają:

Uwaga: poniższe artefakty są lokalne (robocze) i nie są commitowane do repozytorium
(`.gitignore` ignoruje zawartość `data/raw`, `data/interim`, `data/processed` oraz `models` poza `.gitkeep`).

- `data/processed/X_train.npz` - macierz cech treningowych (sparse)
- `data/processed/X_test.npz` - macierz cech testowych (sparse)
- `data/processed/y_train.csv` - etykiety treningowe
- `data/processed/y_test.csv` - etykiety testowe
- `data/processed/feature_names.json` - nazwy cech po transformacjach
- `data/processed/dataset_metadata.json` - metadane zbioru
- `models/preprocessor.pkl` - kompletny pipeline preprocessingu (fit na train)

## Struktura Projektu

```
FlightDelayAI/
├── data/
│   ├── raw/                 # Oryginalne dane z Kaggle
│   ├── interim/             # Dane pośrednie
│   └── processed/           # Dane finalne do modelowania (.npz + metadane)
├── src/
│   ├── data/
│   │   ├── download_data.py    # Pobieranie danych z Kaggle
│   │   ├── eda.py              # Eksploracyjna analiza danych
│   │   └── preprocessing.py    # Czyszczenie i przetwarzanie
│   ├── features/
│   │   └── build_features.py   # Inżynieria cech
│   ├── models/                 # Moduły modelowania (w przygotowaniu)
│   └── visualization/          # Moduły wizualizacji (w przygotowaniu)
├── models/                  # Zapisane artefakty preprocessingu/modeli
├── reports/
│   └── figures/            # Wygenerowane wykresy
├── requirements.txt
├── README.md
└── CLAUDE.md
```

## Modele

1. **Logistic Regression** (baseline)
2. **Random Forest**
3. **Gradient Boosting**

## Metryki Ewaluacyjne

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

## Licencja

Projekt akademicki - Akademia WSB 2026
