
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "project_outputs" / "ferry_modeling_dataset.csv"
)

OUTPUT_DIR = BASE_DIR / "project_outputs" / "prepared_datasets"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp").reset_index(drop=True)

# --------------------------------------------------
# 3. DEFINE FEATURES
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
# 4. DEFINE FORECAST TARGETS
# --------------------------------------------------

targets = [
    "Target_Sales_15min",
    "Target_Redemptions_15min",
    "Target_Sales_30min",
    "Target_Redemptions_30min",
    "Target_Sales_1hour",
    "Target_Redemptions_1hour",
    "Target_Sales_2hours",
    "Target_Redemptions_2hours"
]

# --------------------------------------------------
# 5. CHRONOLOGICAL TRAIN-TEST SPLIT
# --------------------------------------------------

split_position = int(len(df) * 0.80)

split_timestamp = df.loc[split_position, "Timestamp"]

print("\n========== DATASET PREPARATION ==========")

print("\nTotal records:", len(df))

print("Training period ends before:", split_timestamp)

print("Testing period starts from:", split_timestamp)

# --------------------------------------------------
# 6. PREPARE SEPARATE DATASETS
# --------------------------------------------------

summary = []

for target in targets:

    required_columns = feature_columns + [target]

    # Keep only rows with complete features and target
    valid_data = df[
        ["Timestamp"] + required_columns
    ].dropna().copy()

    # Split according to original chronological boundary
    train_data = valid_data[
        valid_data["Timestamp"] < split_timestamp
    ]

    test_data = valid_data[
        valid_data["Timestamp"] >= split_timestamp
    ]

    # Save training and testing datasets
    train_file = OUTPUT_DIR / f"{target}_train.csv"

    test_file = OUTPUT_DIR / f"{target}_test.csv"

    train_data.to_csv(train_file, index=False)

    test_data.to_csv(test_file, index=False)

    summary.append({
        "Target": target,
        "Training_Records": len(train_data),
        "Testing_Records": len(test_data),
        "Total_Valid_Records": len(valid_data),
        "Training_Start": (
            train_data["Timestamp"].min()
            if not train_data.empty else None
        ),
        "Training_End": (
            train_data["Timestamp"].max()
            if not train_data.empty else None
        ),
        "Testing_Start": (
            test_data["Timestamp"].min()
            if not test_data.empty else None
        ),
        "Testing_End": (
            test_data["Timestamp"].max()
            if not test_data.empty else None
        )
    })

    print(f"\nTarget: {target}")

    print("Training records:", len(train_data))

    print("Testing records:", len(test_data))

# --------------------------------------------------
# 7. SAVE SUMMARY
# --------------------------------------------------

summary_df = pd.DataFrame(summary)

summary_path = OUTPUT_DIR / "dataset_split_summary.csv"

summary_df.to_csv(summary_path, index=False)

print("\n========== PREPARATION COMPLETED ==========")

print("\nDataset split summary:")

print(summary_df.to_string(index=False))

print("\nAll training and testing datasets saved successfully!")

print("\nOutput folder:", OUTPUT_DIR)
