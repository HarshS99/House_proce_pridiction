# House Price Prediction

This repository contains a beginner-friendly end-to-end house price prediction project built with Python. It includes data generation, cleaning, exploratory data analysis, model training, evaluation, and a Streamlit web app for predictions.

## Project Structure

```
house-price-prediction/
│
├── data/
│   ├── generate_sample_data.py
│   └── house_prices.csv (generated after running train.py)
├── notebook/
│   └── house_price_prediction.ipynb
├── model/
│   └── house_price_model.pkl (created after training)
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

## Setup Instructions

1. Create and activate a Python environment (recommended):

```bash
python -m venv venv
source venv/bin/activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Train the model and generate the dataset:

```bash
python train.py
```

4. Start the Streamlit app:

```bash
streamlit run app.py
```

## What the Project Does

- Generates a sample housing dataset when none is available
- Handles missing values and duplicate rows
- Encodes categorical features with one-hot encoding
- Scales numeric features using standard scaling
- Trains and compares:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor
- Evaluates models using MAE, MSE, and R2 score
- Saves the best-performing model as a pickle file
- Deploys a simple web app to collect inputs and display price predictions

## Sample Predictions

Try these sample inputs in the Streamlit app:

- Bedrooms: 3
- Bathrooms: 2.0
- Square Footage: 1800
- Location: Suburb
- Year Built: 2010
- Garage Size: 2

Expected output: `Estimated House Price: $<some estimate based on trained model>`

## Notes

- The project is designed for local experimentation and learning.
- The generated dataset is synthetic but structured around realistic housing relationships.
- The best model is selected automatically based on the highest R2 score.
