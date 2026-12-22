"""Show actual versus predicted RUL for each official FD001 test engine."""

from pathlib import Path

import numpy as np
import pandas as pd

from industrial_sentinel.pipeline import ID, RUL, attach_test_rul, load_artifact, make_features, read_cmapss

ROOT = Path(__file__).resolve().parent


def main() -> None:
    artifact = load_artifact(ROOT / "models" / "best_model.joblib")
    test = read_cmapss(ROOT / "data" / "raw" / "test_FD001.txt")
    final_rul = pd.read_csv(ROOT / "data" / "raw" / "RUL_FD001.txt", sep=r"\s+", header=None)[0]
    test = attach_test_rul(test, final_rul)

    # The official test RUL labels apply at each engine's final observed cycle.
    latest = test.groupby(ID, sort=True).tail(1).copy()
    features = make_features(test)
    predicted = artifact["model"].predict(features.loc[latest.index])

    comparison = pd.DataFrame({
        "engine_id": latest[ID].to_numpy(),
        "actual_RUL_cycles": latest[RUL].to_numpy(),
        "predicted_RUL_cycles": np.maximum(predicted, 0).round(1),
    })
    comparison["absolute_error_cycles"] = (
        comparison["actual_RUL_cycles"] - comparison["predicted_RUL_cycles"]
    ).abs().round(1)

    output = ROOT / "results" / "test_predictions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output, index=False)
    print(comparison.head(10).to_string(index=False))
    print(f"\nOverall MAE: {comparison['absolute_error_cycles'].mean():.2f} cycles")
    print(f"Saved all {len(comparison)} engines to: {output}")


if __name__ == "__main__":
    main()
