import os
import pickle

import streamlit as st

MODEL_PATH = os.path.join("model", "house_price_model.pkl")


def load_model(filepath: str):
    """Load the serialized model pipeline from disk."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Trained model not found. Run `python train.py` first to create {filepath}."
        )
    with open(filepath, "rb") as file:
        return pickle.load(file)


def main():
    st.set_page_config(page_title="House Price Predictor", page_icon="🏠")
    st.title("House Price Prediction")
    st.write(
        "Provide the home features below and click Predict to estimate the sale price."
    )

    bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Bathrooms", min_value=1.0, max_value=6.0, value=2.0, step=0.5)
    sqft = st.number_input("Square Footage", min_value=300, max_value=8000, value=1500)
    location = st.selectbox(
        "Location",
        ["Downtown", "Suburb", "Countryside", "Beachside"],
    )
    year_built = st.number_input("Year Built", min_value=1900, max_value=2024, value=2005)
    garage_size = st.number_input("Garage Size (vehicles)", min_value=0, max_value=5, value=2)

    if st.button("Predict Price"):
        model = load_model(MODEL_PATH)
        input_data = [
            {
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "sqft": sqft,
                "location": location,
                "year_built": year_built,
                "garage_size": garage_size,
            }
        ]
        predicted_price = model.predict(input_data)[0]
        st.success(
            f"Estimated House Price: ${predicted_price:,.0f}"
        )
        st.info("This estimate comes from a Random Forest model trained on sample data.")


if __name__ == "__main__":
    main()
