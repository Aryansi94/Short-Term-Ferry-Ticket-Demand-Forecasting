
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "dataset" / "Toronto Island Ferry Tickets.csv"
OUTPUT_DIR = BASE_DIR / "project_outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


print("\n========== FERRY TICKET DATA INSPECTION ==========\n")

df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")

print("\nOriginal Dataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())


df["Timestamp"] = pd.to_datetime(
    df["Timestamp"],
    errors="coerce"
)

invalid_timestamps = df["Timestamp"].isna().sum()

df = df.dropna(subset=["Timestamp"])


duplicate_rows = df.duplicated().sum()

duplicate_timestamps = df["Timestamp"].duplicated().sum()


df = df.sort_values("Timestamp").reset_index(drop=True)


missing_values = df.isnull().sum()


negative_sales = (df["Sales Count"] < 0).sum()

negative_redemptions = (
    df["Redemption Count"] < 0
).sum()


time_difference = df["Timestamp"].diff()

expected_interval = pd.Timedelta(minutes=15)

gap_count = (
    time_difference > expected_interval
).sum()

missing_intervals = int(
    (
        time_difference[time_difference > expected_interval]
        / expected_interval
    ).round().sum()
    - gap_count
)


start_date = df["Timestamp"].min()

end_date = df["Timestamp"].max()


report = {
    "Metric": [
        "Total Records",
        "Total Columns",
        "Invalid Timestamps",
        "Duplicate Rows",
        "Duplicate Timestamps",
        "Missing Cell Values",
        "Negative Sales Counts",
        "Negative Redemption Counts",
        "Time Gaps Greater Than 15 Minutes",
        "Estimated Missing 15-Minute Intervals",
        "Starting Timestamp",
        "Ending Timestamp"
    ],

    "Value": [
        len(df),
        len(df.columns),
        invalid_timestamps,
        duplicate_rows,
        duplicate_timestamps,
        missing_values.sum(),
        negative_sales,
        negative_redemptions,
        gap_count,
        missing_intervals,
        str(start_date),
        str(end_date)
    ]
}

quality_report = pd.DataFrame(report)

cleaned_path = OUTPUT_DIR / "chronological_ferry_data.csv"

report_path = OUTPUT_DIR / "data_quality_report.csv"

df.to_csv(cleaned_path, index=False)

quality_report.to_csv(report_path, index=False)

print("\n========== DATA QUALITY REPORT ==========\n")

print(quality_report.to_string(index=False))

print("\nFirst 5 Chronological Records:")

print(df.head().to_string(index=False))

print("\nLast 5 Chronological Records:")

print(df.tail().to_string(index=False))

print("\n========== FILES SAVED SUCCESSFULLY ==========")

print(cleaned_path)

print(report_path)

print("\nDATA INSPECTION COMPLETED SUCCESSFULLY!")
