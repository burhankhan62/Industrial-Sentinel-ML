"""Data preparation and model saving helpers for NASA C-MAPSS FD001."""

from pathlib import Path

import joblib
import pandas as pd

ID = "engine_id"
CYCLE = "cycle"
RUL = "RUL"

SETTING_COLUMNS = [f"setting_{number}" for number in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{number}" for number in range(1, 22)]
RAW_FEATURES = [CYCLE] + SETTING_COLUMNS + SENSOR_COLUMNS
FEATURES = RAW_FEATURES.copy()


def column_names():
    """Return the column names in a raw FD001 text file."""
    return [ID, CYCLE] + SETTING_COLUMNS + SENSOR_COLUMNS


def read_cmapss(path):
    """Read one whitespace-separated NASA FD001 file."""
    return pd.read_csv(path, sep=r"\s+", header=None, names=column_names())


def attach_training_rul(frame):
    """Calculate RUL for every training cycle."""
    result = frame.copy()
    last_cycle = result.groupby(ID)[CYCLE].transform("max")
    result[RUL] = last_cycle - result[CYCLE]
    return result


def attach_test_rul(frame, final_rul):
    """Add the provided final RUL label to each test engine's cycles."""
    result = frame.copy()
    final_rul = pd.Series(final_rul).reset_index(drop=True)
    engine_ids = sorted(result[ID].unique())

    if len(engine_ids) != len(final_rul):
        raise ValueError("The RUL label count must match the number of test engines.")

    rul_by_engine = dict(zip(engine_ids, final_rul))
    last_cycle = result.groupby(ID)[CYCLE].transform("max")
    # Test labels describe each engine's last observed cycle, so add cycles remaining to each row.
    result[RUL] = result[ID].map(rul_by_engine) + last_cycle - result[CYCLE]
    return result


def make_features(frame):
    """Use cycle, operating settings, and sensor readings as model inputs."""
    missing_columns = [column for column in RAW_FEATURES if column not in frame.columns]
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"Input is missing required columns: {missing_text}")

    return frame[FEATURES].copy().reset_index(drop=True)


def save_artifact(path, model, metadata):
    """Save the fitted model, feature order, and run details together."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "features": FEATURES, "metadata": metadata},
        path,
        compress=3,
    )


def load_artifact(path):
    """Load a saved model bundle and check that it has the expected parts."""
    artifact = joblib.load(path)
    if not isinstance(artifact, dict):
        raise ValueError("Invalid model file. Run python train_model.py to rebuild it.")

    for key in ("model", "features", "metadata"):
        if key not in artifact:
            raise ValueError("This is an old model file. Run python train_model.py to rebuild it.")

    if artifact["features"] != FEATURES:
        raise ValueError("The saved model uses old features. Run python train_model.py to rebuild it.")

    return artifact
