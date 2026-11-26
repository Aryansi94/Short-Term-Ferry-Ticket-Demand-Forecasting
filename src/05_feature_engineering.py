
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "project_outputs" / "chronological_ferry_data.csv"

OUTPUT_PATH = BASE_DIR / "project_outputs" / "ferry_modeling_dataset.csv"

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp").drop_duplicates(
    subset=["Timestamp"]
)

df = df.set_index("Timestamp")

# --------------------------------------------------
# 3. CREATE COMPLETE 15-MINUTE TIME INDEX
# --------------------------------------------------

full_index = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="15min"
)

# Missing timestamps remain NaN.
# We do NOT fill them with zero or interpolation.

regular_df = df[
    ["Sales Count", "Redemption Count"]
].reindex(full_index)

regular_df.index.name = "Timestamp"

# --------------------------------------------------
# 4. CURRENT INTERVAL FEATURES
# --------------------------------------------------

features = pd.DataFrame(index=regular_df.index)

features["Current_Sales"] = regular_df["Sales Count"]

features["Current_Redemptions"] = regular_df["Redemption Count"]

# --------------------------------------------------
# 5. LAG FEATURES
# --------------------------------------------------

for lag in [1, 2, 4, 8]:

    features[f"Sales_Lag_{lag}"] = (
        regular_df["Sales Count"].shift(lag)
    )

    features[f"Redemption_Lag_{lag}"] = (
        regular_df["Redemption Count"].shift(lag)
    )

# --------------------------------------------------
# 6. ROLLING FEATURES
# --------------------------------------------------

for column in ["Sales Count", "Redemption Count"]:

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

# --------------------------------------------------
# 7. TIME-BASED FEATURES
# --------------------------------------------------

features["Hour"] = features.index.hour

features["Day_Number"] = features.index.day_of_week

features["Month"] = features.index.month

features["Day_of_Month"] = features.index.day

features["Is_Weekend"] = (
    features.index.day_of_week >= 5
).astype(int)

# --------------------------------------------------
# 8. FUTURE FORECASTING TARGETS
# --------------------------------------------------

forecast_horizons = {
    "15min": 1,
    "30min": 2,
    "1hour": 4,
    "2hours": 8
}

for horizon, intervals in forecast_horizons.items():

    features[f"Target_Sales_{horizon}"] = (
        regular_df["Sales Count"].shift(-intervals)
    )

    features[f"Target_Redemptions_{horizon}"] = (
        regular_df["Redemption Count"].shift(-intervals)
    )

# --------------------------------------------------
# 9. KEEP ONLY ORIGINAL OBSERVED TIMESTAMPS
# --------------------------------------------------

observed_timestamps = df.index

modeling_df = features.loc[observed_timestamps].copy()

modeling_df = modeling_df.reset_index()

# --------------------------------------------------
# 10. SAVE DATASET
# --------------------------------------------------

modeling_df.to_csv(OUTPUT_PATH, index=False)

# --------------------------------------------------
# 11. SUMMARY
# --------------------------------------------------

print("\n========== FEATURE ENGINEERING COMPLETED ==========")

print("\nOriginal dataset records:", len(df))

print("Generated modeling records:", len(modeling_df))

print("\nGenerated feature columns:")
print(list(modeling_df.columns))

print("\nMissing values in generated dataset:")
print(modeling_df.isnull().sum())

print("\nOutput saved at:")
print(OUTPUT_PATH)

print("\nFeature engineering completed successfully!")
