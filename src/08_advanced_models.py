
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "project_outputs" / "prepared_datasets"

MODELING_PATH = (
    BASE_DIR / "project_outputs" / "ferry_modeling_dataset.csv"
)

OUTPUT_DIR = BASE_DIR / "project_outputs" / "advanced_results"

MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. FEATURE COLUMNS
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
# 3. FORECASTING TARGETS
# --------------------------------------------------

targets = {
    "Target_Sales_15min": 15,
    "Target_Redemptions_15min": 15,
    "Target_Sales_30min": 30,
    "Target_Redemptions_30min": 30,
    "Target_Sales_1hour": 60,
    "Target_Redemptions_1hour": 60,
    "Target_Sales_2hours": 120,
    "Target_Redemptions_2hours": 120
}

# --------------------------------------------------
# 4. CHRONOLOGICAL SPLIT BOUNDARY
# --------------------------------------------------

modeling_df = pd.read_csv(MODELING_PATH)

modeling_df["Timestamp"] = pd.to_datetime(
    modeling_df["Timestamp"]
)

split_position = int(len(modeling_df) * 0.80)

split_timestamp = modeling_df.loc[
    split_position, "Timestamp"
]

print("\n========== ADVANCED MODEL TRAINING ==========")

print("\nChronological split boundary:", split_timestamp)

# --------------------------------------------------
# 5. EVALUATION FUNCTION
# --------------------------------------------------

def evaluate_model(actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    denominator = np.abs(actual).sum()

    wape = (
        np.abs(actual - predicted).sum()
        / denominator * 100
        if denominator != 0 else np.nan
    )

    smape_denominator = (
        np.abs(actual) + np.abs(predicted)
    )

    smape_values = np.divide(
        2 * np.abs(actual - predicted),
        smape_denominator,
        out=np.zeros_like(actual, dtype=float),
        where=smape_denominator != 0
    )

    smape = smape_values.mean() * 100

    return mae, rmse, wape, smape

# --------------------------------------------------
# 6. DEFINE MACHINE LEARNING MODELS
# --------------------------------------------------

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )
}

results = []

# --------------------------------------------------
# 7. TRAIN MODELS FOR EACH FORECASTING TARGET
# --------------------------------------------------

for target, horizon_minutes in targets.items():

    print("\n----------------------------------------")
    print("Forecast target:", target)
    print("----------------------------------------")

    train_path = DATA_DIR / f"{target}_train.csv"

    test_path = DATA_DIR / f"{target}_test.csv"

    train_df = pd.read_csv(train_path)

    test_df = pd.read_csv(test_path)

    train_df["Timestamp"] = pd.to_datetime(
        train_df["Timestamp"]
    )

    test_df["Timestamp"] = pd.to_datetime(
        test_df["Timestamp"]
    )

    # ----------------------------------------------
    # 8. REMOVE TRAINING TARGETS CROSSING TEST PERIOD
    # ----------------------------------------------

    safe_training_end = (
        split_timestamp
        - pd.Timedelta(minutes=horizon_minutes)
    )

    train_df = train_df[
        train_df["Timestamp"] < safe_training_end
    ].copy()

    if train_df.empty or test_df.empty:
        print("Insufficient data. Skipping target.")
        continue

    X_train = train_df[feature_columns]

    y_train = train_df[target]

    X_test = test_df[feature_columns]

    y_test = test_df[target].to_numpy(dtype=float)

    print("Training records after purge:", len(X_train))

    print("Testing records:", len(X_test))

    # ----------------------------------------------
    # 9. TRAIN AND EVALUATE EACH MODEL
    # ----------------------------------------------

    for model_name, model in models.items():

        print("\nTraining:", model_name)

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        # Ticket counts cannot be negative
        predictions = np.maximum(predictions, 0)

        mae, rmse, wape, smape = evaluate_model(
            y_test,
            predictions
        )

        results.append({
            "Target": target,
            "Model": model_name,
            "Training_Records": len(X_train),
            "Testing_Records": len(X_test),
            "MAE": mae,
            "RMSE": rmse,
            "WAPE_Percent": wape,
            "SMAPE_Percent": smape
        })

        # Save trained model
        model_filename = (
            f"{target}_{model_name.replace(' ', '_')}.joblib"
        )

        joblib.dump(
            model,
            MODEL_DIR / model_filename
        )

        print("MAE:", round(mae, 3))

        print("RMSE:", round(rmse, 3))

        print("WAPE:", round(wape, 3), "%")

        # Save individual predictions
        prediction_df = pd.DataFrame({
            "Timestamp": test_df["Timestamp"],
            "Actual": y_test,
            "Predicted": predictions
        })

        prediction_filename = (
            f"{target}_{model_name.replace(' ', '_')}_predictions.csv"
        )

        prediction_df.to_csv(
            OUTPUT_DIR / prediction_filename,
            index=False
        )

# --------------------------------------------------
# 10. SAVE ADVANCED MODEL RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_path = (
    OUTPUT_DIR / "advanced_model_comparison.csv"
)

results_df.to_csv(results_path, index=False)

# --------------------------------------------------
# 11. DISPLAY FINAL RESULTS
# --------------------------------------------------

print("\n========== ADVANCED MODEL COMPARISON ==========")

if not results_df.empty:

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}"
        )
    )

else:

    print("No models were successfully evaluated.")

print("\nAdvanced model training completed!")

print("\nResults saved at:", results_path)

print("\nTrained models saved in:", MODEL_DIR)
