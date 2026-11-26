
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "project_outputs"
    / "chronological_ferry_data.csv"
)

OUTPUT_DIR = BASE_DIR / "project_outputs"

# ==========================================
# 2. LOAD DATASET
# ==========================================

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp").reset_index(drop=True)

print("\n========== TEMPORAL PATTERN ANALYSIS ==========\n")

# ==========================================
# 3. EXTRACT TIME FEATURES
# ==========================================

df["Date"] = df["Timestamp"].dt.date

df["Year"] = df["Timestamp"].dt.year

df["Month"] = df["Timestamp"].dt.month

df["Month_Name"] = df["Timestamp"].dt.month_name()

df["Day_Name"] = df["Timestamp"].dt.day_name()

df["Day_Number"] = df["Timestamp"].dt.day_of_week

df["Hour"] = df["Timestamp"].dt.hour

df["Minute"] = df["Timestamp"].dt.minute

df["Time_Slot"] = (
    df["Hour"].astype(str).str.zfill(2)
    + ":"
    + df["Minute"].astype(str).str.zfill(2)
)

# ==========================================
# 4. HOURLY DEMAND ANALYSIS
# ==========================================

hourly = (
    df.groupby("Hour")
    .agg(
        Total_Sales=("Sales Count", "sum"),
        Total_Redemptions=("Redemption Count", "sum"),
        Average_Sales=("Sales Count", "mean"),
        Average_Redemptions=("Redemption Count", "mean"),
        Recorded_Intervals=("Timestamp", "count")
    )
    .reset_index()
)

hourly.to_csv(
    OUTPUT_DIR / "hourly_demand_analysis.csv",
    index=False
)

print("\n========== HOURLY DEMAND ==========\n")

print(
    hourly.sort_values(
        "Average_Sales", ascending=False
    ).head(10).to_string(index=False)
)

# ==========================================
# 5. WEEKDAY DEMAND ANALYSIS
# ==========================================

weekday = (
    df.groupby("Day_Number")
    .agg(
        Total_Sales=("Sales Count", "sum"),
        Total_Redemptions=("Redemption Count", "sum"),
        Average_Sales=("Sales Count", "mean"),
        Average_Redemptions=("Redemption Count", "mean"),
        Recorded_Intervals=("Timestamp", "count"),
        Active_Days=("Date", "nunique")
    )
    .reset_index()
)

weekday_names = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday["Day_Name"] = weekday["Day_Number"].map(
    lambda x: weekday_names[x]
)

weekday.to_csv(
    OUTPUT_DIR / "weekday_demand_analysis.csv",
    index=False
)

print("\n========== WEEKDAY DEMAND ==========\n")

print(
    weekday.sort_values(
        "Average_Sales", ascending=False
    ).to_string(index=False)
)

# ==========================================
# 6. MONTHLY DEMAND ANALYSIS
# ==========================================

monthly = (
    df.groupby(["Year", "Month", "Month_Name"])
    .agg(
        Total_Sales=("Sales Count", "sum"),
        Total_Redemptions=("Redemption Count", "sum"),
        Average_Sales=("Sales Count", "mean"),
        Average_Redemptions=("Redemption Count", "mean"),
        Recorded_Intervals=("Timestamp", "count"),
        Active_Days=("Date", "nunique")
    )
    .reset_index()
)

monthly.to_csv(
    OUTPUT_DIR / "monthly_demand_analysis.csv",
    index=False
)

print("\n========== TOP 10 MONTHS BY SALES ==========\n")

print(
    monthly.sort_values(
        "Total_Sales", ascending=False
    ).head(10).to_string(index=False)
)

# ==========================================
# 7. DAILY DEMAND ANALYSIS
# ==========================================

daily = (
    df.groupby("Date")
    .agg(
        Total_Sales=("Sales Count", "sum"),
        Total_Redemptions=("Redemption Count", "sum"),
        Recorded_Intervals=("Timestamp", "count")
    )
    .reset_index()
)

daily["Date"] = pd.to_datetime(daily["Date"])

daily["Day_Name"] = daily["Date"].dt.day_name()

daily["Month"] = daily["Date"].dt.month_name()

daily.to_csv(
    OUTPUT_DIR / "daily_demand_analysis.csv",
    index=False
)

print("\n========== DAILY DEMAND ==========\n")

print(daily[
    [
        "Total_Sales",
        "Total_Redemptions",
        "Recorded_Intervals"
    ]
].describe())

# ==========================================
# 8. ZERO COUNT ANALYSIS
# ==========================================

zero_sales = (df["Sales Count"] == 0).sum()

zero_redemptions = (
    df["Redemption Count"] == 0
).sum()

zero_both = (
    (df["Sales Count"] == 0)
    & (df["Redemption Count"] == 0)
).sum()

zero_summary = pd.DataFrame({
    "Metric": [
        "Total Records",
        "Zero Sales Intervals",
        "Zero Redemption Intervals",
        "Both Counts Zero"
    ],
    "Value": [
        len(df),
        zero_sales,
        zero_redemptions,
        zero_both
    ]
})

zero_summary.to_csv(
    OUTPUT_DIR / "zero_count_analysis.csv",
    index=False
)

print("\n========== ZERO COUNT ANALYSIS ==========\n")

print(zero_summary.to_string(index=False))

# ==========================================
# 9. SALES AND REDEMPTION CORRELATION
# ==========================================

correlation = df[
    ["Sales Count", "Redemption Count"]
].corr()

correlation.to_csv(
    OUTPUT_DIR / "sales_redemption_correlation.csv"
)

print("\n========== SALES-REDEMPTION CORRELATION ==========\n")

print(correlation)

# ==========================================
# 10. SAVE FEATURE-ENRICHED DATA
# ==========================================

df.to_csv(
    OUTPUT_DIR / "temporal_analysis_data.csv",
    index=False
)

print("\n========== ANALYSIS COMPLETED ==========")

print("\nAll temporal analysis files saved successfully!")
