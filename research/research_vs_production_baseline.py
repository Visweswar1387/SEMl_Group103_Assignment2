"""Research-code baseline used for comparison.

This script intentionally mixes loading, cleaning, feature engineering, encoding,
training, and evaluation. The production replacement is in src/house_price_ml/.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def run_research_baseline(path="data/data.csv"):
    df = pd.read_csv(path).drop_duplicates()
    df = df[df["price"] > 0].copy()
    df["house_age"] = 2015 - df["yr_built"]
    df["total_area"] = df["sqft_living"] + df["sqft_basement"]
    df["renovated"] = (df["yr_renovated"] > 0).astype(int)
    for col in ["city", "statezip"]:
        df[col] = LabelEncoder().fit_transform(df[col])
    features = [
        "bedrooms",
        "bathrooms",
        "sqft_living",
        "sqft_lot",
        "floors",
        "waterfront",
        "view",
        "condition",
        "sqft_above",
        "sqft_basement",
        "yr_built",
        "yr_renovated",
        "house_age",
        "total_area",
        "renovated",
        "city",
        "statezip",
    ]
    X_train, X_test, y_train, y_test = train_test_split(
        df[features], df["price"], test_size=0.2, random_state=42
    )
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    return {
        "r2": r2_score(y_test, pred),
        "mae": mean_absolute_error(y_test, pred),
        "rmse": np.sqrt(mean_squared_error(y_test, pred)),
    }


if __name__ == "__main__":
    print(run_research_baseline())
