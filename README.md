# Ad Click Prediction - CTR Model

A machine learning application that predicts whether a user will click on an advertisement based on demographic and usage data using Logistic Regression.

## Project Overview

This project implements a **Click-Through Rate (CTR) prediction model** with an interactive web interface. It trains a logistic regression model on advertising data and allows users to input their profile information to receive predictions about ad click probability.

## Features

- **Machine Learning Model**: Logistic Regression for binary classification
- **Interactive Web Interface**: Built with Streamlit for easy user interaction
- **Real-time Predictions**: Enter user data and get instant predictions
- **Model Evaluation**: Includes accuracy metrics and classification reports

## Project Files

- `CTR.py` - Main Streamlit application with model training and prediction
- `advertising2.csv` - Dataset containing user demographics and ad click data
- `app.ipynb` - Jupyter notebook for data exploration and analysis
- `requiremets.txt` - Project dependencies

## Dataset Features

The model uses the following features to predict ad clicks:

- **Daily Time Spent on Site** - Time spent browsing in minutes
- **Age** - User's age in years
- **Area Income** - User's area income
- **Daily Internet Usage** - Daily internet usage in minutes
- **Male** - Gender flag (0 = Female, 1 = Male)

**Target Variable**: `Clicked on Ad` (0 = Not clicked, 1 = Clicked)

## Installation

1. Install Python dependencies:
```bash
pip install -r requiremets.txt
```

Note: Fix the typo in `requiremets.txt` (should be `scikit-learn` instead of `sikit-learn`).

## Usage

Run the Streamlit application:
```bash
streamlit run CTR.py
```

Then open your browser to `http://localhost:8501` and:
1. Review the dataset overview
2. Enter user demographics
3. Click "Predict" to see if the model predicts an ad click

## Dependencies

- `pandas` - Data manipulation and analysis
- `scikit-learn` - Machine learning algorithms
- `streamlit` - Web application framework

## Model Performance

The logistic regression model is evaluated using:
- **Accuracy Score** - Overall model correctness
- **Confusion Matrix** - True/False positives and negatives
- **Classification Report** - Precision, Recall, and F1-Score

## Future Improvements

- Feature engineering and selection optimization
- Try advanced models (Random Forest, Gradient Boosting)
- Cross-validation for better model evaluation
- Hyperparameter tuning
- Data preprocessing and handling missing values
