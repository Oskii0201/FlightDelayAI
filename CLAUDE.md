# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FlightDelayAI is an academic machine learning project for predicting flight delays based on historical data. This is a team project for the "Projekt zespołowy SI DG" course at Akademia WSB, taught by mgr Adam Mastalerz.

**Research Question**: Can we effectively predict flight delays using classical machine learning algorithms based on available historical flight data?

**Classification Task**: Binary classification - Delayed (1) if delay > 15 minutes, Not Delayed (0) otherwise.

## Dataset

- **Source**: Kaggle Flight Delays Dataset - https://www.kaggle.com/datasets/usdot/flight-delays
- **Scope**: US domestic flights
- **Key Features**: Date, airline, origin/destination airports, scheduled/actual times, delay minutes, flight distance
- **Target Variable**: Binary - Delayed (1) if delay > 15 minutes, Not Delayed (0) otherwise
- **Split**: 80% training, 20% testing, with 5-fold cross-validation

## Project Architecture

This project follows the complete AI lifecycle with 4 mandatory stages:

### 1. Data Acquisition (Pozyskiwanie danych)
- Download dataset from Kaggle
- Initial data loading and exploration
- Understanding data structure and characteristics

### 2. Preprocessing & Feature Engineering
- **Data Cleaning**:
  - Remove missing values
  - Eliminate incomplete records
  - Analyze delay distribution
- **Feature Engineering**:
  - Extract day of week from date
  - Extract month
  - Transform departure time to numerical/time intervals
  - Create binary "delayed" variable
- **Encoding**:
  - One-Hot Encoding for airlines
  - One-Hot Encoding for origin/destination airports
- **Scaling**:
  - Normalize flight distance and other numerical features
- **Data Split**:
  - 80% training, 20% testing
  - 5-fold cross-validation

### 3. Model Training (Trening AI)
- **Baseline Model**: Logistic Regression (interpretable, baseline)
- **Random Forest**: Ensemble method, good with tabular data
- **Gradient Boosting**: Sequential weak learner improvement
- Hyperparameter tuning
- Cross-validation

### 4. Evaluation & Visualization (Ewaluacja)
- **Required Metrics**:
  - Accuracy
  - Precision
  - Recall
  - F1-score
  - Confusion Matrix
  - ROC-AUC
- **Visualizations**:
  - Training curves (Loss/Accuracy)
  - Confusion matrices
  - Model comparison charts
  - Feature importance plots

## Team Structure

- **Oskar Dybaś**: EDA, preprocessing, feature engineering, dataset preparation
- **Jakub Duma**: Model implementation, hyperparameter tuning, cross-validation, model comparison
- **Mateusz Gajda**: Model evaluation, metrics analysis, visualization, final report and presentation

## Academic Requirements

### Draft Deliverable (Graded!)
Must contain:
1. Project title and problem description
2. Dataset link and description
3. Planned preprocessing approach
4. Initial algorithm selection
5. Team role division

### Final Deliverables
1. **Source Code**: Working project (.py or .ipynb notebooks)
2. **Technical Documentation**: PDF describing each stage (data source, cleaning, model choice)
3. **Individual Report**: PDF with detailed contribution of each team member
4. **Presentation**: PPTX/PDF for 25-30 min presentation

### Final Presentation Structure
1. Project overview and problem definition
2. Data source and preprocessing challenges
3. Model description and justification
4. Results and visualizations (charts, metrics)
5. **DEMO** (screenshots, recording, or live code execution)
6. Conclusions and potential future development

## Development Commands

### Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt
```

### Running Scripts (Oskar's Part)
```bash
# 1. Data download from Kaggle
python src/data/download_data.py

# 2. Exploratory Data Analysis
python src/data/eda.py

# 3. Data preprocessing
python src/data/preprocessing.py

# 4. Feature engineering
python src/features/build_features.py
```

**Note**: Model training (Jakub) and evaluation (Mateusz) modules will be implemented by respective team members.

## Project Structure

```
FlightDelayAI/
├── data/
│   ├── raw/                 # Original data from Kaggle
│   ├── interim/             # Intermediate processed data
│   └── processed/           # Final cleaned data for modeling
├── notebooks/
│   ├── 01_EDA.ipynb        # Exploratory Data Analysis (Oskar)
│   ├── 02_preprocessing.ipynb  # Data preprocessing (Oskar)
│   ├── 03_feature_engineering.ipynb  # Feature creation (Oskar)
│   ├── 04_modeling.ipynb   # Model training (Jakub)
│   └── 05_evaluation.ipynb # Results analysis (Mateusz)
├── src/
│   ├── data/               # Data loading and preprocessing scripts
│   ├── features/           # Feature engineering scripts
│   ├── models/             # Model training and prediction
│   └── visualization/      # Visualization scripts
├── models/                 # Trained model files
├── reports/
│   ├── figures/           # Generated visualizations
│   └── draft.pdf          # Project draft
├── requirements.txt
├── README.md
└── CLAUDE.md
```

## Key Libraries

- **Data Processing**: pandas, numpy
- **Machine Learning**: scikit-learn
- **Visualization**: matplotlib, seaborn, plotly
- **Jupyter**: jupyter, ipykernel
- **Utilities**: kaggle (for dataset download)

## Best Practices for Academic Project

1. **Reproducibility**: Always set random seeds for consistent results
2. **Documentation**: Include detailed markdown cells in notebooks explaining each step
3. **Code Quality**: Clean, well-commented code with descriptive variable names
4. **Visualizations**: Professional, publication-quality plots with proper labels and titles
5. **Version Control**: Use Git for tracking changes (GitHub/GitLab recommended)
6. **Individual Contributions**: Clearly document who did what in commit messages

## Important Notes

- This is an ACADEMIC project - highest attention to detail required
- Draft is GRADED - must be submitted before end of class
- Each student must upload files individually to MS Teams
- Final version due one day before second meeting
- Presentation time: 25-30 minutes
- Be prepared for questions from instructor and other groups
- Maximum grade for second term (poprawka): 3.0

## Instructor Contact

- **Name**: mgr Adam Mastalerz
- **Email**: adam.mastalerz@wsb.edu.pl
- **Platform**: MS Teams (all materials and assignments)
- **Office Hours**: By appointment

When contacting, always include:
- Full name and student ID number
- Program and semester
- Subject name: "Projekt zespołowy SI DG"
