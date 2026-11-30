
from pathlib import Path
import numpy as np
import pandas as pd


def load_data(file_path: str | Path) -> pd.DataFrame:
    """Load the industrial annealing dataset."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_excel(
        path,
        sheet_name="Hoja2",
        header=1,
    )

    df.columns = df.columns.str.strip()

    required_columns = [
        "RH- Carga",
        "RH-Tiempo Neto carga",
        "RH- Peso Carga",
        "RH- Temperatura Saturacion",
        "RH- Tiempo Saturacion",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


import numpy as np


LOAD_COLUMNS = [
    "RH- Carga",
    "Material",
    "RH-Tiempo Neto carga",
    "RH- Peso Carga",
    "RH- Temperatura Saturacion",
    "RH- Tiempo Saturacion",
    "RH- Horno",
    "RH-Familia acero",
    "TDM- Peso de Salida",
    "RH- Espesor",
    "RH- Ancho",
    "RH- Fecha Produccion",
]


def _unique_numeric(series):
    """Return one numeric value, or NaN if inconsistent."""
    values = pd.to_numeric(series, errors="coerce")
    values = values.dropna().unique()

    if len(values) == 1:
        return float(values[0])

    return np.nan


def _weighted_mean(values, weights):
    """Calculate a weighted mean using valid positive weights."""
    values = pd.to_numeric(values, errors="coerce")
    weights = pd.to_numeric(weights, errors="coerce")

    valid = (
        values.notna()
        & weights.notna()
        & (weights > 0)
    )

    if not valid.any():
        return np.nan

    return float(
        np.average(values[valid], weights=weights[valid])
    )


def build_load_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate material-level observations into industrial loads."""

    missing = [c for c in LOAD_COLUMNS if c not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = df.copy()

    data["RH- Carga"] = data["RH- Carga"].astype("string")
    data["Material"] = data["Material"].astype("string")

    data = data.dropna(subset=["RH- Carga", "Material"])

    # Retain one observation per load-material combination.
    data = data.drop_duplicates(
        subset=["RH- Carga", "Material"],
        keep="first",
    )

    records = []

    for load_id, group in data.groupby(
        "RH- Carga", sort=False
    ):
        fechas = pd.to_datetime(
            group["RH- Fecha Produccion"],
            errors="coerce",
        ).dropna().unique()

        fecha_produccion = (
            pd.Timestamp(fechas[0])
            if len(fechas) == 1
            else pd.NaT
        )

        weights = pd.to_numeric(
            group["TDM- Peso de Salida"],
            errors="coerce",
        )

        valid_weights = weights.where(weights > 0)

        families = group["RH-Familia acero"].dropna()

        record = {
            "carga": load_id,
            "n_rollos": len(group),
            "peso_carga_kg": _unique_numeric(
                group["RH- Peso Carga"]
            ),
            "peso_rollos_kg": valid_weights.sum(
                min_count=1
            ),
            "tiempo_neto_min": _unique_numeric(
                group["RH-Tiempo Neto carga"]
            ),
            "temp_sat_F": _unique_numeric(
                group["RH- Temperatura Saturacion"]
            ),
            "tiempo_sat_min": _unique_numeric(
                group["RH- Tiempo Saturacion"]
            ),
            "espesor_ponderado_mm": _weighted_mean(
                group["RH- Espesor"], weights
            ),
            "ancho_ponderado_mm": _weighted_mean(
                group["RH- Ancho"], weights
            ),
            "n_familias": families.nunique(),
            "familia_dominante": (
                families.mode().iloc[0]
                if not families.empty else pd.NA
            ),
            "horno": (
                group["RH- Horno"].iloc[0]
                if group["RH- Horno"].nunique(
                    dropna=False
                ) == 1 else pd.NA
            ),
            "fecha_produccion": fecha_produccion,
            "fecha_consistente": len(fechas) == 1,
        }

        records.append(record)

    result = pd.DataFrame(records)

    if result.empty:
        return result

    # Zero is treated as unknown, not as a physical temperature.
    result.loc[
        result["temp_sat_F"] <= 0, "temp_sat_F"
    ] = np.nan

    result.loc[
        result["tiempo_sat_min"] < 0, "tiempo_sat_min"
    ] = np.nan

    result["temp_sat_C"] = (
        result["temp_sat_F"] - 32
    ) * 5 / 9

    result["diferencia_peso_kg"] = (
        result["peso_rollos_kg"]
        - result["peso_carga_kg"]
    )

    result["peso_consistente"] = (
        result["diferencia_peso_kg"].abs() <= 1.0
    )

    return result
