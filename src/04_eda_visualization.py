
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "project_outputs" / "chronological_ferry_data.csv"

OUTPUT_DIR = BASE_DIR / "project_outputs" / "eda_charts"

OUTPUT_DIR.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_PATH)

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.sort_values("Timestamp")

df["Hour"] = df["Timestamp"].dt.hour
df["Day_Name"] = df["Timestamp"].dt.day_name()
df["Month"] = df["Timestamp"].dt.month
df["Year_Month"] = df["Timestamp"].dt.to_period("M").astype(str)
df["Date"] = df["Timestamp"].dt.date

sns.set_theme(style="whitegrid")

# ==========================================
# 3. HOURLY DEMAND CHART
# ==========================================

hourly = df.groupby("Hour")["Sales Count"].mean()

plt.figure(figsize=(12, 5))

sns.lineplot(x=hourly.index, y=hourly.values, marker="o")

plt.title("Average Ferry Ticket Sales by Hour")
plt.xlabel("Hour of Day")
plt.ylabel("Average Sales per Recorded Interval")
plt.xticks(range(24))
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "hourly_demand.png", dpi=300)
plt.close()

# ==========================================
# 4. WEEKDAY DEMAND CHART
# ==========================================

weekday_order = [
    "Monday", "Tuesday", "Wednesday",
    "Thursday", "Friday", "Saturday", "Sunday"
]

weekday = (
    df.groupby("Day_Name")["Sales Count"]
    .mean()
    .reindex(weekday_order)
)

plt.figure(figsize=(12, 5))

sns.barplot(x=weekday.index, y=weekday.values)

plt.title("Average Ferry Ticket Sales by Weekday")
plt.xlabel("Day of Week")
plt.ylabel("Average Sales per Recorded Interval")
plt.xticks(rotation=30)

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "weekday_demand.png", dpi=300)
plt.close()

# ==========================================
# 5. MONTHLY SEASONALITY CHART
# ==========================================

monthly = df.groupby("Year_Month")["Sales Count"].mean()

plt.figure(figsize=(15, 5))

plt.plot(monthly.index, monthly.values)

plt.title("Monthly Average Ferry Ticket Sales")
plt.xlabel("Year-Month")
plt.ylabel("Average Sales per Recorded Interval")
plt.xticks(rotation=90)

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "monthly_demand.png", dpi=300)
plt.close()

# ==========================================
# 6. DAILY SALES DISTRIBUTION
# ==========================================

daily = (
    df.groupby("Date")["Sales Count"]
    .sum()
)

plt.figure(figsize=(10, 5))

sns.histplot(daily, bins=40, kde=True)

plt.title("Distribution of Daily Ferry Ticket Sales")
plt.xlabel("Daily Sales")
plt.ylabel("Number of Days")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "daily_sales_distribution.png", dpi=300)
plt.close()

# ==========================================
# 7. SALES VS REDEMPTIONS
# ==========================================

plt.figure(figsize=(9, 6))

sns.scatterplot(
    data=df,
    x="Sales Count",
    y="Redemption Count",
    alpha=0.25
)

plt.title("Ticket Sales vs Ticket Redemptions")
plt.xlabel("Sales Count")
plt.ylabel("Redemption Count")

plt.tight_layout()

plt.savefig(OUTPUT_DIR / "sales_redemption_scatter.png", dpi=300)
plt.close()

# ==========================================
# 8. DISPLAY COMPLETION
# ==========================================

print("\n========== EDA VISUALIZATION COMPLETED ==========")

print("\nCharts generated:")

for file in OUTPUT_DIR.glob("*.png"):
    print(file.name)

print("\nAll charts saved successfully!")
