
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import mean_absolute_error, mean_squared_error

# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "project_outputs" / "prepared_datasets"

OUTPUT_DIR = BASE_DIR / "project_outputs" / "baseline_results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. FORECAST TARGETS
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

results = []

# --------------------------------------------------
# 3. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    denominator = np.abs(actual).sum()

    wape = (
        np.abs(actual - predicted).sum() / denominator * 100
        if denominator != 0 else np.nan
    )

    smape_denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        2 * np.abs(actual - predicted),
        smape_denominator,
        out=np.zeros_like(actual, dtype=float),
        where=smape_denominator != 0
    )

    smape = smape_values.mean() * 100

    return mae, rmse, wape, smape

# --------------------------------------------------
# 4. TRAIN AND EVALUATE BASELINE MODELS
# --------------------------------------------------

for target in targets:

    test_path = DATA_DIR / f"{target}_test.csv"

    test_df = pd.read_csv(test_path)

    target_type = (
        "Sales" if "Sales" in target else "Redemptions"
    )

    if target_type == "Sales":

        current_column = "Current_Sales"

        rolling_column = "Sales Count_Rolling_Mean_1H"

    else:

        current_column = "Current_Redemptions"

        rolling_column = "Redemption Count_Rolling_Mean_1H"

    actual = test_df[target].to_numpy(dtype=float)

    # ----------------------------------------------
    # MODEL 1: NAIVE FORECAST
    # ----------------------------------------------

    naive_predictions = test_df[
        current_column
    ].to_numpy(dtype=float)

    mae, rmse, wape, smape = evaluate_model(
        actual,
        naive_predictions
    )

    results.append({
        "Target": target,
        "Model": "Naive Forecast",
        "Test_Records": len(actual),
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape,
        "SMAPE_Percent": smape
    })

    # ----------------------------------------------
    # MODEL 2: MOVING AVERAGE
    # ----------------------------------------------

    moving_df = test_df.dropna(
        subset=[rolling_column]
    ).copy()

    moving_actual = moving_df[
        target
    ].to_numpy(dtype=float)

    moving_predictions = moving_df[
        rolling_column
    ].to_numpy(dtype=float)

    mae, rmse, wape, smape = evaluate_model(
        moving_actual,
        moving_predictions
    )

    results.append({
        "Target": target,
        "Model": "Moving Average (1 Hour)",
        "Test_Records": len(moving_actual),
        "MAE": mae,
        "RMSE": rmse,
        "WAPE_Percent": wape,
        "SMAPE_Percent": smape
    })

    print(f"\nTarget: {target}")

    print("Naive Forecast MAE:", results[-2]["MAE"])

    print("Moving Average MAE:", results[-1]["MAE"])

# --------------------------------------------------
# 5. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT_DIR / "baseline_model_comparison.csv",
    index=False
)

# --------------------------------------------------
# 6. DISPLAY FINAL COMPARISON
# --------------------------------------------------

print("\n========== BASELINE MODEL COMPARISON ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nResults saved successfully!")

print(
    "\nOutput file:",
    OUTPUT_DIR / "baseline_model_comparison.csv"
)
