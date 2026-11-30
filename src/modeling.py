
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)

NUMERIC_FEATURES = [
    "peso_carga_kg",
    "n_rollos",
    "n_familias",
]

CATEGORICAL_FEATURES = [
    "horno",
    "familia_dominante",
]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "tiempo_neto_min"

def prepare_features(data):
    """Prepare predictors without fitting transformations."""
    x = data[FEATURES].copy()

    for col in NUMERIC_FEATURES:
        x[col] = pd.to_numeric(x[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        x[col] = x[col].map(
            lambda value: (
                str(value) if pd.notna(value) else np.nan
            )
        ).astype(object)

    return x

def make_model(name):
    """Create a fresh regression model."""

    if name == "Mediana":
        return DummyRegressor(strategy="median")

    preprocessing = ColumnTransformer([
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            NUMERIC_FEATURES,
        ),
        (
            "cat",
            Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="Desconocido",
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]),
            CATEGORICAL_FEATURES,
        ),
    ])

    estimators = {
        "Ridge": Ridge(alpha=10.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150,
            max_leaf_nodes=15,
            min_samples_leaf=10,
            l2_regularization=1.0,
            random_state=42,
        ),
    }

    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", estimators[name]),
    ])

def run_modeling(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Compare models using temporal validation."""

    required = [
        "carga",
        "fecha_produccion",
        TARGET,
    ] + FEATURES

    for label, frame in [("train", train), ("test", test)]:
        missing = [
            col for col in required
            if col not in frame.columns
        ]

        if missing:
            raise ValueError(
                f"Missing {label} columns: {missing}"
            )

        if (
            frame["carga"].isna().any()
            or frame["carga"].duplicated().any()
        ):
            raise ValueError(
                f"Invalid or duplicated loads in {label}"
            )

    if set(train["carga"]) & set(test["carga"]):
        raise ValueError("Train/test load overlap")

    train = train.copy()
    test = test.copy()

    for frame in (train, test):
        frame["fecha_produccion"] = pd.to_datetime(
            frame["fecha_produccion"],
            errors="coerce",
        )

        frame[TARGET] = pd.to_numeric(
            frame[TARGET],
            errors="coerce",
        )

        if frame["fecha_produccion"].isna().any():
            raise ValueError("Missing production dates")

        if (
            frame[TARGET].isna().any()
            or (frame[TARGET] <= 0).any()
        ):
            raise ValueError("Missing or invalid target")

    train = train.sort_values(
        ["fecha_produccion", "carga"]
    ).reset_index(drop=True)

    test = test.sort_values(
        ["fecha_produccion", "carga"]
    ).reset_index(drop=True)

    if (
        train["fecha_produccion"].max()
        > test["fecha_produccion"].min()
    ):
        raise ValueError("Train/test chronology overlap")

    if len(train) < 30 or len(test) < 2:
        raise ValueError(
            "Insufficient data for evaluation"
        )

    x_train = prepare_features(train)
    x_test = prepare_features(test)

    y_train = train[TARGET]
    y_test = test[TARGET]

    names = [
        "Mediana",
        "Ridge",
        "Random Forest",
        "Gradient Boosting",
    ]

    # Expanding-window temporal cross-validation
    splitter = TimeSeriesSplit(n_splits=4)

    rows = []

    for name in names:
        scores = []

        for fit_idx, val_idx in splitter.split(x_train):
            model = make_model(name)

            model.fit(
                x_train.iloc[fit_idx],
                y_train.iloc[fit_idx],
            )

            predicted = model.predict(
                x_train.iloc[val_idx]
            )

            scores.append(
                mean_absolute_error(
                    y_train.iloc[val_idx],
                    predicted,
                )
            )

        rows.append({
            "modelo": name,
            "cv_mae_mean": float(np.mean(scores)),
            "cv_mae_std": float(np.std(scores)),
        })

    comparison = pd.DataFrame(rows).sort_values(
        "cv_mae_mean"
    ).reset_index(drop=True)

    winner_name = str(comparison.iloc[0]["modelo"])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison.to_csv(
        output_dir / "cv_model_comparison.csv",
        index=False,
    )

    # Evaluate the selected model and baseline once
    evaluations = []

    predictions = test[
        ["carga", "fecha_produccion", TARGET]
    ].copy()

    for name in dict.fromkeys(["Mediana", winner_name]):
        model = make_model(name)
        model.fit(x_train, y_train)

        y_pred = model.predict(x_test)

        evaluations.append({
            "modelo": name,
            "mae_min": mean_absolute_error(
                y_test, y_pred
            ),
            "rmse_min": np.sqrt(
                mean_squared_error(y_test, y_pred)
            ),
            "r2": r2_score(y_test, y_pred),
        })

        if name == winner_name:
            predictions["prediccion_min"] = y_pred
            predictions["error_min"] = (
                y_pred - y_test.to_numpy()
            )

            joblib.dump(
                model,
                output_dir / "best_model.joblib",
            )

    test_metrics = pd.DataFrame(evaluations)

    test_metrics.to_csv(
        output_dir / "test_metrics.csv",
        index=False,
    )

    predictions.to_csv(
        output_dir / "test_predictions.csv",
        index=False,
    )

    return {
        "winner": winner_name,
        "cv": comparison,
        "test": test_metrics,
    }