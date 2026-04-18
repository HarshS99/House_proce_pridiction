import os
import pickle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from data.generate_sample_data import generate_sample_dataset


DATA_PATH = os.path.join("data", "house_prices.csv")
MODEL_PATH = os.path.join("model", "house_price_model.pkl")
PLOT_DIR = os.path.join("notebook", "plots")

NUMERIC_FEATURES = ["bedrooms", "bathrooms", "sqft", "year_built", "garage_size"]
CATEGORICAL_FEATURES = ["location"]
TARGET_COLUMN = "price"


def load_dataset(filepath: str = DATA_PATH) -> pd.DataFrame:
    """Load the dataset from CSV and generate it if missing."""
    if not os.path.exists(filepath):
        print(f"Dataset not found at {filepath}. Generating sample dataset...")
        generate_sample_dataset(filepath)
    return pd.read_csv(filepath)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by removing duplicates and handling basic missing values."""
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def plot_eda(df: pd.DataFrame) -> None:
    """Generate beginner-friendly EDA plots and save them."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    sns.set_style("whitegrid")

    # Histogram for numerical features
    plt.figure(figsize=(10, 6))
    df["price"].hist(bins=30, color="#4c72b0")
    plt.title("Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "histogram_price.png"))
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    corr = df[[*NUMERIC_FEATURES, TARGET_COLUMN]].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Matrix")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "correlation_heatmap.png"))
    plt.close()

    # Scatter plot: sqft vs price
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x="sqft", y="price", hue="location", data=df, alpha=0.7)
    plt.title("Square Footage vs Price")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "scatter_sqft_price.png"))
    plt.close()

    # Box plot: location vs price
    plt.figure(figsize=(10, 6))
    sns.boxplot(x="location", y="price", data=df)
    plt.title("Location vs Price")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_DIR, "boxplot_location_price.png"))
    plt.close()

    print(f"EDA plots saved to {PLOT_DIR}")


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate a trained model and return regression metrics."""
    y_pred = model.predict(X_test)
    return {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "R2": r2_score(y_test, y_pred),
    }


def train_and_compare_models(X_train, y_train, X_test, y_test):
    """Train multiple regressors and compare performance metrics."""
    preprocessor = build_preprocessor()
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42, max_depth=8),
        "Random Forest": RandomForestRegressor(random_state=42, n_estimators=150, max_depth=12),
    }
    results = {}
    pipelines = {}

    for name, model in candidates.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("regressor", model)]
        )
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)
        results[name] = metrics
        pipelines[name] = pipeline
        print(f"{name} performance: MAE={metrics['MAE']:.2f}, MSE={metrics['MSE']:.2f}, R2={metrics['R2']:.4f}")

    return results, pipelines


def select_best_model(results: dict, pipelines: dict):
    """Choose the model with the highest R2 score."""
    best_model_name = max(results, key=lambda name: results[name]["R2"])
    print(f"Best model selected: {best_model_name}")
    return best_model_name, pipelines[best_model_name]


def save_model(model, filepath: str = MODEL_PATH) -> None:
    """Save trained model pipeline to a pickle file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved trained model to {filepath}")


def main() -> None:
    df = load_dataset()
    df = clean_data(df)
    plot_eda(df)

    # Split dataset for training and evaluation
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    results, pipelines = train_and_compare_models(X_train, y_train, X_test, y_test)
    best_name, best_pipeline = select_best_model(results, pipelines)
    save_model(best_pipeline)

    # Show final comparison table
    print("\nModel evaluation summary:")
    for model_name, metrics in results.items():
        print(
            f"- {model_name}: MAE={metrics['MAE']:.2f}, MSE={metrics['MSE']:.2f}, R2={metrics['R2']:.4f}"
        )

    print("\nTraining complete. Use `streamlit run app.py` to launch the web app.")


if __name__ == "__main__":
    main()
