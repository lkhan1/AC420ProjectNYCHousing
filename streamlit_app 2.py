import csv
import json
from pathlib import Path
import joblib

import streamlit as st

DATA_DIR = Path(__file__).resolve().parent


@st.cache_data
def load_data():
    model = json.loads((DATA_DIR / "settings.json").read_text())
    with (DATA_DIR / "neighborhood_medians.csv").open(newline="") as file:
        neighborhood_medians = {
            (row["NEIGHBORHOOD"], row["HOME TYPE"]): float(row["ESTIMATED PRICE"])
            for row in csv.DictReader(file)
        }
    with (DATA_DIR / "brooklyn_medians.csv").open(newline="") as file:
        borough_medians = {
            row["HOME TYPE"]: float(row["ESTIMATED PRICE"])
            for row in csv.DictReader(file)
        }
    return model, neighborhood_medians, borough_medians


st.set_page_config(page_title="Brooklyn Home Price Estimator", layout="centered")
model, neighborhood_medians, borough_medians = load_data()

model_path = DATA_DIR / "housing_model.pkl"

st.write("File size:", model_path.stat().st_size, "bytes")

with open(model_path, "rb") as f:
    st.write("File header:", repr(f.read(50)))
trained_model = joblib.load(DATA_DIR / "housing_model.pkl.gz")

year = model["valuation_year"]

st.title("Brooklyn Home Price Estimator")
st.write(f"Estimate a **{year} sale price** for a one-, two-, or three-family home.")

with st.form("home"):
    location, kind = st.columns(2)
    neighborhoods = list(model["neighborhoods"])
    home_types = list(model["home_types"])
    neighborhood = location.selectbox(
        "Neighborhood", neighborhoods, index=neighborhoods.index("BAY RIDGE"),
        format_func=str.title,
    )
    home_type = kind.selectbox("Home type", home_types, index=home_types.index("Two-family"))
    area, construction = st.columns(2)
    square_feet = area.number_input("Gross square feet", min_value=1, value=2000, step=100)
    year_built = construction.number_input("Year built", min_value=1, max_value=year, value=1925)
    submitted = st.form_submit_button("Estimate sale price", type="primary")

if submitted:
    prediction_data = pd.DataFrame({
        "neighborhood": [neighborhood],
        "home_type": [home_type],
        "square_feet": [square_feet],
        "age": [year - year_built]
    })

    estimated_price = float(
        trained_model.predict(prediction_data).iloc[0]
    )
    comparable = neighborhood_medians.get((neighborhood, home_type))
    comparable_area = neighborhood.title() if comparable is not None else "Brooklyn overall"
    if comparable is None:
        comparable = borough_medians[home_type]

    estimate_column, comparable_column = st.columns(2)
    estimate_column.metric("Estimated sale price", f"${estimated_price:,.0f}")
    comparable_column.metric("Comparable-sales median", f"${comparable:,.0f}")
    st.caption(f"Comparable sales are from 2022–2024 in {comparable_area}, for the same home type.")

st.divider()
st.subheader("How accurate was the model?")
st.write(
    f"Based on held-out {year} sales, the model's estimated "
    f"home prices differed from actual sale prices by "
    f"**${model['test_mae']:,.0f} on average**, "
    f"counting misses in either direction."
)
with st.expander("Model and data"):
    st.write(
        "The estimator uses an ordinary least squares regression trained on 2022–2024 sales. "
        "It uses neighborhood, property type, gross square footage, and age at sale. "
        "The comparable-sales median is shown alongside the estimate."
    )
    st.markdown(
        "[Source: NYC Department of Finance annualized sales data]"
        "(https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page)"
    )
