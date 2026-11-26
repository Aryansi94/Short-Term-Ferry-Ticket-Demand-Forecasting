
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "project_outputs" / "chronological_ferry_data.csv"

OUTPUT_DIR = BASE_DIR / "project_outputs"

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp").reset_index(drop=True)

print("\n========== MISSING INTERVAL ANALYSIS ==========\n")

# ==========================================
# 3. CALCULATE TIME DIFFERENCES
# ==========================================

df["Time_Difference"] = df["Timestamp"].diff()

df["Gap_Minutes"] = (
    df["Time_Difference"].dt.total_seconds() / 60
)

expected_minutes = 15

# ==========================================
# 4. IDENTIFY GAPS
# ==========================================

gaps = df[df["Gap_Minutes"] > expected_minutes].copy()

gaps["Missing_Intervals"] = (
    gaps["Gap_Minutes"] / expected_minutes
).round() - 1

# Check whether timestamps align with
# the expected 15-minute interval grid.

gaps["Aligned_To_15_Minutes"] = np.isclose(
    gaps["Gap_Minutes"] % expected_minutes,
    0
)

gaps["Gap_Category"] = pd.cut(
    gaps["Gap_Minutes"],
    bins=[15, 30, 60, 360, 1440, 10080, float("inf")],
    labels=[
        "16-30 Minutes",
        "31-60 Minutes",
        "1-6 Hours",
        "6-24 Hours",
        "1-7 Days",
        "More Than 7 Days"
    ]
)

# ==========================================
# 5. GAP SUMMARY
# ==========================================

print("Total Time Gaps:", len(gaps))

print(
    "Estimated Missing Intervals:",
    int(gaps["Missing_Intervals"].sum())
)

print(
    "Gaps Not Aligned To 15 Minutes:",
    (~gaps["Aligned_To_15_Minutes"]).sum()
)

print("\nGap Category Distribution:")

print(gaps["Gap_Category"].value_counts().sort_index())

# ==========================================
# 6. GAP DETAILS
# ==========================================

gap_details = gaps[
    [
        "Timestamp",
        "Time_Difference",
        "Gap_Minutes",
        "Missing_Intervals",
        "Aligned_To_15_Minutes",
        "Gap_Category"
    ]
].copy()

gap_details.to_csv(
    OUTPUT_DIR / "gap_details.csv",
    index=False
)

# ==========================================
# 7. DAILY RECORD COUNTS
# ==========================================

df["Date"] = df["Timestamp"].dt.date

daily_counts = (
    df.groupby("Date")
    .size()
    .reset_index(name="Recorded_Intervals")
)

daily_counts["Date"] = pd.to_datetime(
    daily_counts["Date"]
)

daily_counts.to_csv(
    OUTPUT_DIR / "daily_record_counts.csv",
    index=False
)

print("\nDaily Record Count Statistics:")

print(daily_counts["Recorded_Intervals"].describe())

# ==========================================
# 8. MONTHLY COVERAGE
# ==========================================

df["Year_Month"] = df["Timestamp"].dt.to_period("M").astype(str)

monthly_coverage = (
    df.groupby("Year_Month")
    .agg(
        Total_Records=("Timestamp", "count"),
        Active_Days=("Date", "nunique"),
        Total_Sales=("Sales Count", "sum"),
        Total_Redemptions=("Redemption Count", "sum")
    )
    .reset_index()
)

monthly_coverage.to_csv(
    OUTPUT_DIR / "monthly_coverage.csv",
    index=False
)

print("\nFirst 10 Monthly Records:")

print(monthly_coverage.head(10).to_string(index=False))

print("\nLast 10 Monthly Records:")

print(monthly_coverage.tail(10).to_string(index=False))

# ==========================================
# 9. TIMESTAMP ALIGNMENT CHECK
# ==========================================

minutes = (
    df["Timestamp"].dt.hour * 60
    + df["Timestamp"].dt.minute
)

alignment_issues = (
    minutes % expected_minutes != 0
).sum()

print("\nTimestamp Alignment Issues:", alignment_issues)

# ==========================================
# 10. SAVE GAP SUMMARY
# ==========================================

summary = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Total Gaps",
        "Estimated Missing Intervals",
        "Non-Aligned Gaps",
        "Timestamp Alignment Issues",
        "Average Gap Minutes",
        "Maximum Gap Minutes"
    ],

    "Value": [
        len(df),
        len(gaps),
        int(gaps["Missing_Intervals"].sum()),
        int((~gaps["Aligned_To_15_Minutes"]).sum()),
        int(alignment_issues),
        gaps["Gap_Minutes"].mean(),
        gaps["Gap_Minutes"].max()
    ]
})

summary.to_csv(
    OUTPUT_DIR / "gap_analysis_summary.csv",
    index=False
)

print("\n========== GAP ANALYSIS COMPLETED ==========")

print(summary.to_string(index=False))

print("\nOutput files saved successfully!")
