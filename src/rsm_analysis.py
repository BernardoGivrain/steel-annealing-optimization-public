"""Temporal comparison of multiple regression and quadratic response surfaces.

Uses training data only. Outlier thresholds are estimated within each CV fold.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

from src.modeling import FEATURES, TARGET, make_model, prepare_features

CONTINUOUS = ["peso_carga_kg", "n_rollos"]
OTHER_NUMERIC = ["n_familias"]
CATEGORICAL = ["horno", "familia_dominante"]


def make_ols_model(quadratic: bool = False) -> Pipeline:
    """OLS with main effects or a second-order surface in weight and rolls."""
    continuous_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    if quadratic:
        continuous_steps.append(
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False))
        )
    preprocessing = ColumnTransformer([
        ("continuous", Pipeline(continuous_steps), CONTINUOUS),
        ("other_numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), OTHER_NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Desconocido")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), CATEGORICAL),
    ])
    return Pipeline([
        ("preprocessing", preprocessing),
        ("regressor", LinearRegression()),
    ])


def _validate_training_data(train: pd.DataFrame) -> pd.DataFrame:
    required = ["carga", "fecha_produccion", TARGET] + FEATURES
    missing = [col for col in required if col not in train.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    data = train.copy()
    if data["carga"].isna().any() or data["carga"].duplicated().any():
        raise ValueError("Missing or duplicated load identifiers")
    data["fecha_produccion"] = pd.to_datetime(data["fecha_produccion"], errors="coerce")
    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")
    if data["fecha_produccion"].isna().any():
        raise ValueError("Invalid production dates")
    if data[TARGET].isna().any() or (data[TARGET] <= 0).any():
        raise ValueError("Invalid target values")
    if len(data) < 30:
        raise ValueError("At least 30 training loads are required")
    return data.sort_values(["fecha_produccion", "carga"]).reset_index(drop=True)


def _filtered_indices(y: pd.Series, indices: np.ndarray) -> np.ndarray:
    """Compute IQR thresholds exclusively on the current fold's fit portion."""
    fit_y = y.iloc[indices]
    q1, q3 = fit_y.quantile([0.25, 0.75])
    iqr = q3 - q1
    mask = fit_y.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return indices[mask.to_numpy()]


def run_rsm_comparison(train: pd.DataFrame, output_dir: str | Path) -> dict:
    """Compare median, filtered Ridge, filtered OLS and filtered quadratic RSM."""
    data = _validate_training_data(train)
    x = prepare_features(data)
    y = data[TARGET]
    strategies = {
        "Mediana": lambda: make_model("Mediana"),
        "Ridge filtrado": lambda: make_model("Ridge"),
        "Regresion multiple": lambda: make_ols_model(quadratic=False),
        "RSM cuadratica": lambda: make_ols_model(quadratic=True),
    }
    records = []
    for fold, (fit_idx, val_idx) in enumerate(TimeSeriesSplit(n_splits=4).split(x), start=1):
        clean_idx = _filtered_indices(y, fit_idx)
        if len(clean_idx) < 20:
            raise ValueError(f"Insufficient filtered training loads in fold {fold}")
        for name, constructor in strategies.items():
            selected = fit_idx if name == "Mediana" else clean_idx
            model = constructor()
            model.fit(x.iloc[selected], y.iloc[selected])
            pred = model.predict(x.iloc[val_idx])
            records.append({
                "fold": fold,
                "modelo": name,
                "n_ajuste": len(selected),
                "n_validacion": len(val_idx),
                "fecha_inicio_validacion": data.iloc[val_idx[0]]["fecha_produccion"],
                "fecha_fin_validacion": data.iloc[val_idx[-1]]["fecha_produccion"],
                "mae_min": float(mean_absolute_error(y.iloc[val_idx], pred)),
                "rmse_min": float(np.sqrt(mean_squared_error(y.iloc[val_idx], pred))),
            })
    folds = pd.DataFrame(records)
    summary = (folds.groupby("modelo", as_index=False)
               .agg(mae_promedio_min=("mae_min", "mean"),
                    mae_desviacion_min=("mae_min", "std"),
                    rmse_promedio_min=("rmse_min", "mean"))
               .sort_values("mae_promedio_min").reset_index(drop=True))

    # Descriptive coefficients from training data only; not an optimization result.
    all_idx = np.arange(len(data))
    clean_idx = _filtered_indices(y, all_idx)
    surface = make_ols_model(quadratic=True)
    surface.fit(x.iloc[clean_idx], y.iloc[clean_idx])
    names = surface.named_steps["preprocessing"].get_feature_names_out()
    coefs = pd.DataFrame({
        "termino": ["intercepto"] + list(names),
        "coeficiente": [float(surface.named_steps["regressor"].intercept_)]
                       + list(surface.named_steps["regressor"].coef_),
    })
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    folds.to_csv(output_dir / "rsm_cv_folds.csv", index=False)
    summary.to_csv(output_dir / "rsm_cv_summary.csv", index=False)
    coefs.to_csv(output_dir / "rsm_coefficients.csv", index=False)
    return {"folds": folds, "summary": summary, "coefficients": coefs,
            "n_rsm_training": len(clean_idx)}
