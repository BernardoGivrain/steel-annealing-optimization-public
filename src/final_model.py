
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.modeling import (
    TARGET,
    make_model,
    prepare_features,
)


def evaluate_selected_model(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Evaluate the previously selected filtered Ridge model."""

    train = train.copy()
    test = test.copy()

    for data in (train, test):
        data[TARGET] = pd.to_numeric(
            data[TARGET], errors="coerce"
        )

        if (
            data[TARGET].isna().any()
            or (data[TARGET] <= 0).any()
        ):
            raise ValueError("Invalid target values")

        data["fecha_produccion"] = pd.to_datetime(
            data["fecha_produccion"], errors="coerce"
        )

        if data["fecha_produccion"].isna().any():
            raise ValueError("Invalid production dates")

        if (
            data["carga"].isna().any()
            or data["carga"].duplicated().any()
        ):
            raise ValueError("Invalid load identifiers")

    if set(train["carga"]) & set(test["carga"]):
        raise ValueError("Train/test overlap")

    if (
        train["fecha_produccion"].max()
        > test["fecha_produccion"].min()
    ):
        raise ValueError("Chronological overlap")

    # Determine outliers using training data only.
    q1 = train[TARGET].quantile(0.25)
    q3 = train[TARGET].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    valid = train[TARGET].between(lower, upper)
    filtered_train = train.loc[valid].copy()

    if len(filtered_train) < 10:
        raise ValueError("Insufficient filtered data")

    # Fit the selected model.
    model = make_model("Ridge")

    model.fit(
        prepare_features(filtered_train),
        filtered_train[TARGET],
    )

    y_true = test[TARGET].to_numpy()
    y_pred = model.predict(prepare_features(test))

    # Baseline fitted on the original training data.
    baseline_value = train[TARGET].median()
    baseline_pred = [
        baseline_value
    ] * len(test)

    def calculate_metrics(name, prediction):
        return {
            "modelo": name,
            "mae_min": mean_absolute_error(
                y_true, prediction
            ),
            "rmse_min": mean_squared_error(
                y_true, prediction
            ) ** 0.5,
            "r2": r2_score(y_true, prediction),
        }

    metrics = pd.DataFrame([
        calculate_metrics("Mediana", baseline_pred),
        calculate_metrics("Ridge filtrado", y_pred),
    ])

    predictions = test[
        ["carga", "fecha_produccion", TARGET]
    ].copy()

    predictions["prediccion_min"] = y_pred
    predictions["error_min"] = y_pred - y_true
    predictions["error_absoluto_min"] = abs(
        predictions["error_min"]
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(
        output_dir / "final_test_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / "final_test_predictions.csv",
        index=False,
    )

    joblib.dump(
        model,
        output_dir / "ridge_filtered.joblib",
    )

    return {
        "metrics": metrics,
        "n_training": len(train),
        "n_filtered": len(filtered_train),
        "n_test": len(test),
    }
