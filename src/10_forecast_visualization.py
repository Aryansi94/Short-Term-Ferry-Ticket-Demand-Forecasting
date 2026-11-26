
import os
import pandas as pd
import matplotlib.pyplot as plt

print("\n========== FORECAST VISUALIZATION ==========\n")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_DIR = os.path.join(
    BASE_DIR, "project_outputs", "advanced_results"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "project_outputs", "forecast_visualizations"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Best models selected in Step 9
best_models = {
    "Target_Sales_15min": "Gradient_Boosting",
    "Target_Sales_30min": "Random_Forest",
    "Target_Sales_1hour": "Random_Forest",
    "Target_Sales_2hours": "Random_Forest",
    "Target_Redemptions_15min": "Random_Forest",
    "Target_Redemptions_30min": "Random_Forest",
    "Target_Redemptions_1hour": "Random_Forest",
    "Target_Redemptions_2hours": "Random_Forest"
}

# Create actual vs predicted charts
for target, model in best_models.items():

    filename = f"{target}_{model}_predictions.csv"
    filepath = os.path.join(INPUT_DIR, filename)

    if not os.path.exists(filepath):
        print(f"File not found: {filename}")
        continue

    df = pd.read_csv(filepath)

    df["Timestamp"] = pd.to_datetime(df["Timestamp"])
    df = df.sort_values("Timestamp")

    # Plot a representative sample of up to 500 observations
    plot_df = df.tail(500)

    plt.figure(figsize=(15, 6))

    plt.plot(
        plot_df["Timestamp"],
        plot_df["Actual"],
        label="Actual Values",
        linewidth=1.5
    )

    plt.plot(
        plot_df["Timestamp"],
        plot_df["Predicted"],
        label="Predicted Values",
        linewidth=1.5
    )

    plt.title(
        f"Actual vs Predicted - {target}",
        fontsize=14
    )

    plt.xlabel("Timestamp")
    plt.ylabel("Ferry Ticket Count")
    plt.xticks(rotation=45)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    chart_name = f"{target}_actual_vs_predicted.png"

    plt.savefig(
        os.path.join(OUTPUT_DIR, chart_name),
        dpi=300
    )

    plt.close()

    print(f"Generated: {chart_name}")


# Create model error comparison chart
comparison_path = os.path.join(
    BASE_DIR,
    "project_outputs",
    "final_model_comparison",
    "all_models_comparison.csv"
)

comparison = pd.read_csv(comparison_path)

plt.figure(figsize=(14, 7))

for model in comparison["Model"].unique():

    model_data = comparison[
        comparison["Model"] == model
    ]

    plt.plot(
        model_data["Target"],
        model_data["MAE"],
        marker="o",
        label=model
    )

plt.title("MAE Comparison Across Forecasting Targets")
plt.xlabel("Forecast Target")
plt.ylabel("Mean Absolute Error")
plt.xticks(rotation=45, ha="right")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "model_mae_comparison.png"),
    dpi=300
)

plt.close()

print("\n========== VISUALIZATION COMPLETED ==========")
print(f"\nAll charts saved in:\n{OUTPUT_DIR}")
