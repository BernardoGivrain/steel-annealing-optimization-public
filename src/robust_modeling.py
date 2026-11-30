
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline

from src.modeling import (
    FEATURES,
    TARGET,
    make_model,
    prepare_features,
)


def make_robust_model():
    """Huber regression with the same preprocessing as Ridge."""
    preprocessing = make_model(
        "Ridge"
    ).named_steps["preprocessing"]

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", HuberRegressor(
            epsilon=1.35,
            alpha=10.0,
            max_iter=2000,
        )),
    ])


def run_robust_comparison(
    train: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:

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

    if (
        data["carga"].isna().any()
        or data["carga"].duplicated().any()
    ):
        raise ValueError("Invalid load identifiers")

    data["fecha_produccion"] = pd.to_datetime(
        data["fecha_produccion"],
        errors="coerce",
    )

    data[TARGET] = pd.to_numeric(
        data[TARGET],
        errors="coerce",
    )

    if data["fecha_produccion"].isna().any():
        raise ValueError("Invalid dates")

    if (
        data[TARGET].isna().any()
        or (data[TARGET] <= 0).any()
    ):
        raise ValueError("Invalid target")

    if len(data) < 30:
        raise ValueError("Insufficient observations")

    data = data.sort_values(
        ["fecha_produccion", "carga"]
    ).reset_index(drop=True)

    x = prepare_features(data)
    y = data[TARGET]

    splitter = TimeSeriesSplit(n_splits=4)
    records = []

    for fold, (fit_idx, val_idx) in enumerate(
        splitter.split(x), start=1
    ):
        y_fit = y.iloc[fit_idx]

        q1 = y_fit.quantile(0.25)
        q3 = y_fit.quantile(0.75)
        iqr = q3 - q1

        valid = y_fit.between(
            q1 - 1.5 * iqr,
            q3 + 1.5 * iqr,
        )

        clean_idx = fit_idx[valid.to_numpy()]

        if len(clean_idx) < 10:
            raise ValueError(
                "Insufficient observations after filtering"
            )

        strategies = {
            "Mediana": (
                make_model("Mediana"),
                fit_idx,
            ),
            "Ridge filtrado": (
                make_model("Ridge"),
                clean_idx,
            ),
            "Huber": (
                make_robust_model(),
                fit_idx,
            ),
        }

        for name, (model, selected_idx) in strategies.items():
            model.fit(
                x.iloc[selected_idx],
                y.iloc[selected_idx],
            )

            predicted = model.predict(
                x.iloc[val_idx]
            )

            records.append({
                "fold": fold,
                "estrategia": name,
                "n_ajuste": len(selected_idx),
                "n_validacion": len(val_idx),
                "mae_min": mean_absolute_error(
                    y.iloc[val_idx],
                    predicted,
                ),
            })

    results = pd.DataFrame(records)

    summary = (
        results.groupby("estrategia")
        .agg(
            mae_promedio_min=("mae_min", "mean"),
            desviacion_min=("mae_min", "std"),
        )
        .reset_index()
        .sort_values("mae_promedio_min")
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "robust_cv_folds.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "robust_comparison.csv",
        index=False,
    )

    return summary
