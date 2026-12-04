import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import joblib
import json

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load data
df = pd.read_csv("nyc_sales.csv", low_memory=False)

df.columns = df.columns.str.strip().str.upper()

# Convert numeric columns
numeric_columns = [
    "SALE PRICE",
    "GROSS SQUARE FEET",
    "LAND SQUARE FEET",
    "YEAR BUILT",
    "ZIP CODE",
    "BOROUGH"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col].astype(str).str.replace(",", ""),
        errors="coerce"
    )

# Extract sale year
df["SALE DATE"] = pd.to_datetime(
    df["SALE DATE"], errors="coerce"
)

df["SALE YEAR"] = df["SALE DATE"].dt.year

# Brooklyn only
df = df[df["BOROUGH"] == 3].copy()

# Identify home types
df["HOME TYPE"] = df[
    "BUILDING CLASS CATEGORY"
].str.strip().str[:2].map({
    "01": "One-family",
    "02": "Two-family",
    "03": "Three-family"
})

# Calculate age
df["AGE AT SALE"] = (
    df["SALE YEAR"] - df["YEAR BUILT"]
)

# Clean data
df = df.dropna(subset=[
    "SALE PRICE",
    "NEIGHBORHOOD",
    "HOME TYPE",
    "GROSS SQUARE FEET",
    "LAND SQUARE FEET",
    "AGE AT SALE",
    "ZIP CODE"
])

df = df[
    (df["SALE PRICE"] >= 100000) &
    (df["GROSS SQUARE FEET"] > 0) &
    (df["LAND SQUARE FEET"] > 0) &
    (df["YEAR BUILT"] > 0) &
    (df["AGE AT SALE"] >= 0) &
    (df["ZIP CODE"] > 0)
].copy()

df["ZIP CODE"] = df["ZIP CODE"].astype(int).astype(str)

# Training and testing datasets
train = df[
    df["SALE YEAR"].between(2020, 2024)
].copy()

test = df[
    df["SALE YEAR"] == 2025
].copy()

# Remove extreme training price outliers
lower = train["SALE PRICE"].quantile(0.01)
upper = train["SALE PRICE"].quantile(0.99)

train = train[
    train["SALE PRICE"].between(lower, upper)
].copy()

# Keep categories supported by the training data
for col in ["NEIGHBORHOOD", "HOME TYPE", "ZIP CODE"]:
    test = test[test[col].isin(train[col])]

# OLS regression
ols_model = smf.ols(
    'Q("SALE PRICE") ~ '
    'C(Q("NEIGHBORHOOD")) + '
    'C(Q("HOME TYPE")) + '
    'Q("GROSS SQUARE FEET") + '
    'Q("LAND SQUARE FEET") + '
    'Q("AGE AT SALE") + '
    'C(Q("ZIP CODE"))',
    data=train
).fit()

ols_predictions = ols_model.predict(test)

# Random Forest
features = [
    "NEIGHBORHOOD",
    "HOME TYPE",
    "GROSS SQUARE FEET",
    "LAND SQUARE FEET",
    "AGE AT SALE",
    "ZIP CODE"
]

categorical = [
    "NEIGHBORHOOD",
    "HOME TYPE",
    "ZIP CODE"
]

numerical = [
    "GROSS SQUARE FEET",
    "LAND SQUARE FEET",
    "AGE AT SALE"
]

preprocessor = ColumnTransformer([
    ("categorical",
     OneHotEncoder(handle_unknown="ignore"),
     categorical),

    ("numerical", "passthrough", numerical)
])

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    ))
])

rf_model.fit(
    train[features],
    train["SALE PRICE"]
)

rf_predictions = rf_model.predict(test[features])

# Model evaluation
def evaluate(actual, predicted):
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(
            mean_squared_error(actual, predicted)
        )),
        "r2": float(r2_score(actual, predicted))
    }

ols_metrics = evaluate(
    test["SALE PRICE"], ols_predictions
)

rf_metrics = evaluate(
    test["SALE PRICE"], rf_predictions
)

print("OLS:", ols_metrics)
print("Random Forest:", rf_metrics)

# Save trained models
joblib.dump(
    ols_model,
    "housing_model.pkl.gz",
    compress=("gzip", 3)
)

joblib.dump(
    rf_model,
    "random_forest.pkl.gz",
    compress=("gzip", 3)
)

# Save comparable-sales medians
train.groupby(
    ["NEIGHBORHOOD", "HOME TYPE"]
)["SALE PRICE"].median().reset_index().rename(
    columns={"SALE PRICE": "ESTIMATED PRICE"}
).to_csv("neighborhood_medians.csv", index=False)

train.groupby(
    "HOME TYPE"
)["SALE PRICE"].median().reset_index().rename(
    columns={"SALE PRICE": "ESTIMATED PRICE"}
).to_csv("brooklyn_medians.csv", index=False)

# Save settings and evaluation results
settings = {
    "valuation_year": 2025,
    "training_period": "2020–2024",
    "test_count": len(test),
    "neighborhoods": sorted(
        train["NEIGHBORHOOD"].unique().tolist()
    ),
    "home_types": sorted(
        train["HOME TYPE"].unique().tolist()
    ),
    "zip_codes": sorted(
        train["ZIP CODE"].unique().tolist()
    ),
    "ols_metrics": ols_metrics,
    "rf_metrics": rf_metrics
}

with open("settings.json", "w") as file:
    json.dump(settings, file, indent=4)
