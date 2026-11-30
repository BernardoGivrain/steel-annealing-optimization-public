
from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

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


def run_outlier_sensitivity(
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

    if data["carga"].isna().any():
        raise ValueError("Missing load identifiers")

    if data["carga"].duplicated().any():
        raise ValueError("Duplicated loads")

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

    records = []
    splitter = TimeSeriesSplit(n_splits=4)

    for fold, (fit_idx, val_idx) in enumerate(
        splitter.split(x), start=1
    ):
        y_fit = y.iloc[fit_idx]

        # Calculate thresholds using only this fold's
        # training observations.
        q1 = y_fit.quantile(0.25)
        q3 = y_fit.quantile(0.75)
        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        valid = y_fit.between(lower, upper)

        clean_idx = fit_idx[valid.to_numpy()]

        scenarios = {
            "Todos": fit_idx,
            "Sin_atipicos_entrenamiento": clean_idx,
        }

        for scenario, selected_idx in scenarios.items():
            for name in MODELS:
                model = make_model(name)

                model.fit(
                    x.iloc[selected_idx],
                    y.iloc[selected_idx],
                )

                predicted = model.predict(
                    x.iloc[val_idx]
                )

                records.append({
                    "fold": fold,
                    "escenario": scenario,
                    "modelo": name,
                    "n_ajuste": len(selected_idx),
                    "n_validacion": len(val_idx),
                    "mae_min": mean_absolute_error(
                        y.iloc[val_idx],
                        predicted,
                    ),
                })

    results = pd.DataFrame(records)

    summary = (
        results.groupby(
            ["modelo", "escenario"],
            as_index=False,
        )["mae_min"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={
            "mean": "mae_promedio_min",
            "std": "desviacion_min",
        })
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "cv_outlier_sensitivity.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "outlier_sensitivity_summary.csv",
        index=False,
    )

    return summary
