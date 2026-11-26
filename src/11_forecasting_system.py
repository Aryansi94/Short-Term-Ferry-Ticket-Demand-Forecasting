
import gc
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "project_outputs"
    / "chronological_ferry_data.csv"
)

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR = (
    BASE_DIR
    / "project_outputs"
    / "forecasting_system"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. MODEL INPUT FEATURES
# --------------------------------------------------

feature_columns = [
    "Current_Sales",
    "Current_Redemptions",
    "Sales_Lag_1",
    "Redemption_Lag_1",
    "Sales_Lag_2",
    "Redemption_Lag_2",
    "Sales_Lag_4",
    "Redemption_Lag_4",
    "Sales_Lag_8",
    "Redemption_Lag_8",
    "Sales Count_Rolling_Mean_1H",
    "Sales Count_Rolling_Std_1H",
    "Redemption Count_Rolling_Mean_1H",
    "Redemption Count_Rolling_Std_1H",
    "Hour",
    "Day_Number",
    "Month",
    "Day_of_Month",
    "Is_Weekend"
]


# --------------------------------------------------
# 3. SELECTED BEST MODELS
# --------------------------------------------------

best_models = {
    "Target_Sales_15min":
        "Target_Sales_15min_Gradient_Boosting.joblib",

    "Target_Sales_30min":
        "Target_Sales_30min_Random_Forest.joblib",

    "Target_Sales_1hour":
        "Target_Sales_1hour_Random_Forest.joblib",

    "Target_Sales_2hours":
        "Target_Sales_2hours_Random_Forest.joblib",

    "Target_Redemptions_15min":
        "Target_Redemptions_15min_Random_Forest.joblib",

    "Target_Redemptions_30min":
        "Target_Redemptions_30min_Random_Forest.joblib",

    "Target_Redemptions_1hour":
        "Target_Redemptions_1hour_Random_Forest.joblib",

    "Target_Redemptions_2hours":
        "Target_Redemptions_2hours_Random_Forest.joblib"
}


# --------------------------------------------------
# 4. FORECAST HORIZONS
# --------------------------------------------------

forecast_minutes = {
    "15min": 15,
    "30min": 30,
    "1hour": 60,
    "2hours": 120
}


# --------------------------------------------------
# 5. LOAD AND PREPARE DATA
# --------------------------------------------------

print("\n========== FERRY DEMAND FORECASTING SYSTEM ==========")

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

df = df.dropna(subset=["Timestamp"])

df = df.sort_values("Timestamp").drop_duplicates(
    subset=["Timestamp"]
)

df = df.set_index("Timestamp")

required_columns = [
    "Sales Count",
    "Redemption Count"
]

for column in required_columns:
    if column not in df.columns:
        raise ValueError(
            f"Required column missing: {column}"
        )

print("\nDataset loaded successfully.")

print("Total observed records:", len(df))

print("Latest dataset timestamp:", df.index.max())


# --------------------------------------------------
# 6. CREATE COMPLETE 15-MINUTE INDEX
# --------------------------------------------------

full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="15min"
)

regular_df = df[
    ["Sales Count", "Redemption Count"]
].reindex(full_index)

regular_df.index.name = "Timestamp"


# --------------------------------------------------
# 7. RECREATE TRAINING FEATURES
# --------------------------------------------------

features = pd.DataFrame(
    index=regular_df.index
)

features["Current_Sales"] = (
    regular_df["Sales Count"]
)

features["Current_Redemptions"] = (
    regular_df["Redemption Count"]
)


# Lag features

for lag in [1, 2, 4, 8]:

    features[f"Sales_Lag_{lag}"] = (
        regular_df["Sales Count"].shift(lag)
    )

    features[f"Redemption_Lag_{lag}"] = (
        regular_df["Redemption Count"].shift(lag)
    )


# Rolling features

for column in [
    "Sales Count",
    "Redemption Count"
]:

    features[f"{column}_Rolling_Mean_1H"] = (
        regular_df[column]
        .shift(1)
        .rolling(window=4, min_periods=4)
        .mean()
    )

    features[f"{column}_Rolling_Std_1H"] = (
        regular_df[column]
        .shift(1)
        .rolling(window=4, min_periods=4)
        .std()
    )


# Time features

features["Hour"] = features.index.hour

features["Day_Number"] = (
    features.index.day_of_week
)

features["Month"] = features.index.month

features["Day_of_Month"] = (
    features.index.day
)

features["Is_Weekend"] = (
    features.index.day_of_week >= 5
).astype(int)


# --------------------------------------------------
# 8. FIND LATEST VALID FORECAST INPUT
# --------------------------------------------------

observed_timestamps = df.index

observed_features = features.loc[
    observed_timestamps
].copy()

valid_features = observed_features.dropna(
    subset=feature_columns
)

if valid_features.empty:
    raise ValueError(
        "No timestamp has all required historical features. "
        "Check the dataset and its historical coverage."
    )

forecast_input = valid_features.iloc[[-1]]

forecast_origin = forecast_input.index[0]

X = forecast_input[feature_columns]

print("\nForecast input prepared successfully.")

print("Forecast origin:", forecast_origin)

print(
    "Latest available data:",
    df.index.max()
)

if forecast_origin < df.index.max():
    print(
        "\nWARNING: The latest dataset record does not "
        "have all required historical features."
    )
    print(
        "The system is using the latest earlier timestamp "
        "with complete features."
    )


# --------------------------------------------------
# 9. GENERATE FORECASTS
# --------------------------------------------------

forecast_results = []

print("\n========== FORECAST RESULTS ==========")

for target, model_filename in best_models.items():

    model_path = MODEL_DIR / model_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path}"
        )

    print("\nLoading model:", model_filename)

    model = joblib.load(model_path)

    # Validate model input feature names when available
    if hasattr(model, "feature_names_in_"):

        if list(model.feature_names_in_) != feature_columns:
            raise ValueError(
                f"Feature mismatch in model: {model_filename}"
            )

    prediction = float(model.predict(X)[0])

    # Ticket counts cannot be negative
    prediction = max(prediction, 0)

    rounded_prediction = int(
        np.floor(prediction + 0.5)
    )

    # Identify forecast horizon
    if target.endswith("_15min"):
        horizon = "15min"

    elif target.endswith("_30min"):
        horizon = "30min"

    elif target.endswith("_1hour"):
        horizon = "1hour"

    elif target.endswith("_2hours"):
        horizon = "2hours"

    else:
        raise ValueError(
            f"Unknown forecast target: {target}"
        )

    target_timestamp = (
        forecast_origin
        + pd.Timedelta(
            minutes=forecast_minutes[horizon]
        )
    )

    result = {
        "Forecast_Origin": forecast_origin,
        "Target_Timestamp": target_timestamp,
        "Target": target,
        "Forecast_Horizon": horizon,
        "Predicted_Count": rounded_prediction,
        "Raw_Prediction": prediction,
        "Model": model_filename
    }

    forecast_results.append(result)

    print("----------------------------------------")
    print("Target:", target)
    print("Forecast timestamp:", target_timestamp)
    print("Predicted ticket count:", rounded_prediction)

    # Release model memory before loading the next model
    del model
    gc.collect()


# --------------------------------------------------
# 10. SAVE FORECAST RESULTS
# --------------------------------------------------

forecast_df = pd.DataFrame(
    forecast_results
)

output_path = (
    OUTPUT_DIR
    / "latest_ferry_demand_forecast.csv"
)

forecast_df.to_csv(
    output_path,
    index=False
)


# --------------------------------------------------
# 11. FINAL SUMMARY
# --------------------------------------------------

print("\n========== FORECASTING COMPLETED ==========")

print("\nForecast origin:", forecast_origin)

print("\nForecast summary:")

print(
    forecast_df[
        [
            "Target",
            "Target_Timestamp",
            "Predicted_Count"
        ]
    ].to_string(index=False)
)

print("\nForecast file saved successfully:")

print(output_path)

print("\nAll eight forecasts generated successfully!")
