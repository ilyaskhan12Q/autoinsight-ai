"""
Generate sample CSV datasets for testing AutoInsight AI.
Run: python sample_data/generate.py
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
out = Path(__file__).parent


def make_house_prices(n=500):
    sqft = rng.integers(800, 4000, n)
    beds = rng.integers(1, 6, n)
    baths = rng.choice([1, 1.5, 2, 2.5, 3], n)
    age = rng.integers(0, 50, n)
    garage = rng.choice([0, 1, 2], n)
    neighborhood = rng.choice(["Urban", "Suburban", "Rural"], n)
    price = (
        sqft * 120 + beds * 8000 + baths * 5000
        - age * 500 + garage * 10000
        + rng.normal(0, 15000, n)
    ).clip(50000, 1_200_000).round(-2)
    df = pd.DataFrame({
        "sqft": sqft, "bedrooms": beds, "bathrooms": baths,
        "house_age": age, "garage_spaces": garage,
        "neighborhood": neighborhood, "price": price.astype(int),
    })
    df.to_csv(out / "house_prices.csv", index=False)
    print(f"✅ house_prices.csv  ({len(df)} rows)")


def make_churn(n=1000):
    tenure = rng.integers(1, 72, n)
    monthly = rng.uniform(20, 120, n).round(2)
    support = rng.integers(0, 10, n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    internet = rng.choice(["DSL", "Fiber optic", "No"], n)
    churn_prob = 1 / (1 + np.exp(0.05 * tenure - 0.02 * monthly + 0.3 * support - 1))
    churn = (rng.uniform(0, 1, n) < churn_prob).astype(int)
    df = pd.DataFrame({
        "tenure_months": tenure, "monthly_charges": monthly,
        "num_support_calls": support, "contract_type": contract,
        "internet_service": internet, "churn": churn,
    })
    df.to_csv(out / "customer_churn.csv", index=False)
    print(f"✅ customer_churn.csv  ({len(df)} rows)")


def make_iris_style(n=200):
    classes = ["setosa", "versicolor", "virginica"]
    means = [(5.0, 3.4, 1.5, 0.2), (5.9, 2.8, 4.3, 1.3), (6.6, 3.0, 5.6, 2.0)]
    rows = []
    for cls, mu in zip(classes, means):
        for _ in range(n // 3):
            sl, sw, pl, pw = [rng.normal(m, 0.4) for m in mu]
            rows.append((round(sl, 1), round(sw, 1), round(pl, 1), round(pw, 1), cls))
    df = pd.DataFrame(rows, columns=["sepal_length", "sepal_width", "petal_length", "petal_width", "species"])
    df.to_csv(out / "iris_sample.csv", index=False)
    print(f"✅ iris_sample.csv  ({len(df)} rows)")


if __name__ == "__main__":
    make_house_prices()
    make_churn()
    make_iris_style()
    print("\nAll sample datasets created in sample_data/")
