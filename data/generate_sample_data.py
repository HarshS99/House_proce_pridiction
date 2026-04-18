import os
import numpy as np
import pandas as pd


def generate_sample_dataset(filepath: str, n_samples: int = 1000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic house pricing dataset and save it to CSV."""
    np.random.seed(random_state)

    bedrooms = np.random.choice([1, 2, 3, 4, 5], size=n_samples, p=[0.1, 0.25, 0.35, 0.2, 0.1])
    bathrooms = np.clip(np.round(bedrooms + np.random.normal(0, 0.5, n_samples), 1), 1.0, 5.0)
    sqft = np.clip(np.random.normal(1500, 500, n_samples).astype(int), 500, 5000)
    locations = np.random.choice(
        ["Downtown", "Suburb", "Countryside", "Beachside"],
        size=n_samples,
        p=[0.25, 0.45, 0.2, 0.1],
    )
    year_built = np.random.randint(1950, 2023, size=n_samples)
    garage_size = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.05, 0.4, 0.4, 0.15])

    location_bonus = {
        "Downtown": 50000,
        "Suburb": 20000,
        "Countryside": -10000,
        "Beachside": 80000,
    }

    base_price = 50000 + sqft * 120 + bedrooms * 15000 + bathrooms * 10000 + garage_size * 7000
    price = (
        base_price
        + np.array([location_bonus[loc] for loc in locations])
        + (year_built - 2000) * 200
        + np.random.normal(0, 25000, n_samples)
    )
    price = np.round(np.clip(price, 30000, None), 0)

    df = pd.DataFrame(
        {
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "sqft": sqft,
            "location": locations,
            "year_built": year_built,
            "garage_size": garage_size,
            "price": price,
        }
    )

    # Add a small number of missing values for realistic data cleaning practice.
    missing_mask = np.random.choice(df.index, size=int(n_samples * 0.03), replace=False)
    df.loc[missing_mask, "bathrooms"] = np.nan
    missing_mask = np.random.choice(df.index, size=int(n_samples * 0.02), replace=False)
    df.loc[missing_mask, "garage_size"] = np.nan

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df.to_csv(filepath, index=False)
    return df


if __name__ == "__main__":
    sample_path = os.path.join(os.path.dirname(__file__), "house_prices.csv")
    generate_sample_dataset(sample_path)
