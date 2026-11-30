from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from src.modeling import (
    FEATURES,
    TARGET,
    make_model,
    prepare_features,
)
from src.modeling import (
    FEATURES,
    TARGET,
    make_model,
    prepare_features,
)


MODELS = [
    "Mediana",
    "Ridge",
    "Random Forest",
    "Gradient Boosting",
]


def run_training_diagnostics(
    train: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Diagnose training data and temporal validation."""

    required = [
        "carga",
        "fecha_produccion",
        TARGET,
    ] + FEATURES

    missing = [
        col for col in required
        if col not in train.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = train.copy()

    data["fecha_produccion"] = pd.to_datetime(
        data["fecha_produccion"],
        errors="coerce",
    )

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce",
    )

    if data["carga"].isna().any():
        raise ValueError("Missing load identifiers")

    if data["carga"].duplicated().any():
        raise ValueError("Duplicated loads")

    if data["fecha_produccion"].isna().any():
        raise ValueError("Invalid production dates")

    if (
        data[TARGET].isna().any()
        or (data[TARGET] <= 0).any()
    ):
        raise ValueError("Invalid target values")

    if len(data) < 30:
        raise ValueError("Insufficient training observations")

    data = data.sort_values(
        ["fecha_produccion", "carga"]
    ).reset_index(drop=True)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Outliers identified only from training data
    q1 = data[TARGET].quantile(0.25)
    q3 = data[TARGET].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outliers = data.loc[
        (data[TARGET] < lower)
        | (data[TARGET] > upper),
        ["carga", "fecha_produccion", TARGET],
    ].copy()

    outliers.to_csv(
        output_dir / "train_outliers.csv",
        index=False,
    )

    # 2. Monthly variation in cycle duration
    data["mes"] = (
        data["fecha_produccion"]
        .dt.to_period("M")
        .astype(str)
    )

    monthly = (
        data.groupby("mes")[TARGET]
        .agg(
            n_cargas="count",
            media_min="mean",
            mediana_min="median",
            minimo_min="min",
            maximo_min="max",
        )
        .reset_index()
    )

    monthly.to_csv(
        output_dir / "monthly_target_summary.csv",
        index=False,
    )

    # 3. Errors in each temporal validation fold
    x = prepare_features(data)
    y = data[TARGET]

    splitter = TimeSeriesSplit(n_splits=4)
    records = []

    for fold, (fit_idx, val_idx) in enumerate(
        splitter.split(x), start=1
    ):
        x_fit = x.iloc[fit_idx]
        x_val = x.iloc[val_idx]

        y_fit = y.iloc[fit_idx]
        y_val = y.iloc[val_idx]

        for name in MODELS:
            model = make_model(name)

            model.fit(x_fit, y_fit)
            predictions = model.predict(x_val)

            records.append({
                "fold": fold,
                "modelo": name,
                "n_entrenamiento": len(fit_idx),
                "n_validacion": len(val_idx),
                "fecha_inicio_validacion": (
                    data.iloc[val_idx[0]]["fecha_produccion"]
                ),
                "fecha_fin_validacion": (
                    data.iloc[val_idx[-1]]["fecha_produccion"]
                ),
                "mediana_entrenamiento": y_fit.median(),
                "mediana_validacion": y_val.median(),
                "mae_min": mean_absolute_error(
                    y_val, predictions
                ),
            })

    folds = pd.DataFrame(records)

    folds.to_csv(
        output_dir / "cv_fold_diagnostics.csv",
        index=False,
    )

    return {
        "n_outliers": len(outliers),
        "lower_threshold": lower,
        "upper_threshold": upper,
        "monthly": monthly,
        "folds": folds,
    }
