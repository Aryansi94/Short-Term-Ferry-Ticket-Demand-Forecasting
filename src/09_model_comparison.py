
import os
import pandas as pd

print("\n========== FINAL MODEL COMPARISON ==========\n")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

baseline_path = os.path.join(
    BASE_DIR, "project_outputs", "baseline_results",
    "baseline_model_comparison.csv"
)

advanced_path = os.path.join(
    BASE_DIR, "project_outputs", "advanced_results",
    "advanced_model_comparison.csv"
)

output_dir = os.path.join(
    BASE_DIR, "project_outputs", "final_model_comparison"
)

os.makedirs(output_dir, exist_ok=True)

# Load baseline and advanced results
baseline = pd.read_csv(baseline_path)
advanced = pd.read_csv(advanced_path)

# Standardize baseline model names
baseline["Model"] = baseline["Model"].replace({
    "Naive Forecast": "Naive",
    "Moving Average (1 Hour)": "Moving Average"
})

# Select required baseline columns
baseline = baseline[
    ["Target", "Model", "Test_Records",
     "MAE", "RMSE", "WAPE_Percent", "SMAPE_Percent"]
].copy()

baseline = baseline.rename(columns={
    "Test_Records": "Testing_Records",
    "WAPE_Percent": "WAPE",
    "SMAPE_Percent": "SMAPE"
})

# Standardize advanced model columns
advanced = advanced[
    ["Target", "Model", "Testing_Records",
     "MAE", "RMSE", "WAPE_Percent", "SMAPE_Percent"]
].copy()

advanced = advanced.rename(columns={
    "WAPE_Percent": "WAPE",
    "SMAPE_Percent": "SMAPE"
})

# Combine all four model types
comparison = pd.concat(
    [baseline, advanced],
    ignore_index=True
)

# Sort results
comparison = comparison.sort_values(
    ["Target", "MAE"]
).reset_index(drop=True)

# Save complete comparison
comparison_path = os.path.join(
    output_dir, "all_models_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

# Select lowest MAE model for each target
best_models = (
    comparison.sort_values("MAE")
    .groupby("Target")
    .first()
    .reset_index()
)

best_path = os.path.join(
    output_dir, "best_model_by_target.csv"
)

best_models.to_csv(best_path, index=False)

# Display results
print("========== ALL MODEL RESULTS ==========\n")
print(comparison.round(3).to_string(index=False))

print("\n========== BEST MODEL FOR EACH TARGET ==========\n")
print(best_models.round(3).to_string(index=False))

print("\n========== FINAL COMPARISON COMPLETED ==========")
print("\nFiles saved:")
print(comparison_path)
print(best_path)
