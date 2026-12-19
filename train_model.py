"""Compare simple regression models for NASA C-MAPSS FD001."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeRegressor

from industrial_sentinel.pipeline import (
    ID,
    RUL,
    attach_test_rul,
    attach_training_rul,
    make_features,
    read_cmapss,
    save_artifact,
)

PROJECT_FOLDER = Path(__file__).resolve().parent
RAW_DATA_FOLDER = PROJECT_FOLDER / "data" / "raw"
MODEL_FILE = PROJECT_FOLDER / "models" / "best_model.joblib"
METRICS_FILE = PROJECT_FOLDER / "results" / "model_metrics.json"
RANDOM_SEED = 42


def make_models():
    """Create the three regression models described in the proposal."""
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_SEED),
        "Random Forest": RandomForestRegressor(random_state=RANDOM_SEED),
    }


def calculate_metrics(actual, predicted):
    """Calculate the regression scores used in the project proposal."""
    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(np.sqrt(mean_squared_error(actual, predicted))),
        "r2": float(r2_score(actual, predicted)),
    }


def main():
    # Load the training data and calculate RUL for each engine cycle.
    training_data = attach_training_rul(
        read_cmapss(RAW_DATA_FOLDER / "train_FD001.txt")
    )
    features = make_features(training_data)
    target = training_data[RUL]

    # Keep each engine in only one part of the validation split.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=RANDOM_SEED,
    )
    training_indices, validation_indices = next(
        splitter.split(features, target, groups=training_data[ID])
    )

    validation_results = {}
    models = make_models()

    for model_name, model in models.items():
        model.fit(features.iloc[training_indices], target.iloc[training_indices])
        predictions = model.predict(features.iloc[validation_indices])
        validation_results[model_name] = calculate_metrics(
            target.iloc[validation_indices], predictions
        )

    # Select the model with the lowest validation MAE.
    selected_model_name = min(
        validation_results,
        key=lambda name: validation_results[name]["mae"],
    )

    # Train the selected model on all training engines.
    selected_model = make_models()[selected_model_name]
    selected_model.fit(features, target)

    # Evaluate the selected model on the official test engine endpoints.
    test_data = read_cmapss(RAW_DATA_FOLDER / "test_FD001.txt")
    final_rul = pd.read_csv(
        RAW_DATA_FOLDER / "RUL_FD001.txt", sep=r"\s+", header=None
    )[0]
    test_data = attach_test_rul(test_data, final_rul)
    final_test_rows = test_data.groupby(ID, sort=True).tail(1)
    test_features = make_features(test_data).iloc[final_test_rows.index]
    test_predictions = selected_model.predict(test_features)

    report = {
        "dataset": "NASA C-MAPSS FD001",
        "target": "Remaining useful life in cycles",
        "features": "Cycle, operating settings, and sensor readings",
        "random_state": RANDOM_SEED,
        "selected_model": selected_model_name,
        "validation": validation_results,
        "official_test": calculate_metrics(
            final_test_rows[RUL], test_predictions
        ),
    }

    save_artifact(MODEL_FILE, selected_model, report)
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    METRICS_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    print(f"Saved model: {MODEL_FILE}")


if __name__ == "__main__":
    main()
