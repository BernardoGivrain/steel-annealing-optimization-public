
from pathlib import Path

import pandas as pd


def audit_loads(
    loads: pd.DataFrame,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Flag suspicious records without deleting observations."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = loads.copy()

    time = pd.to_numeric(
        data["tiempo_neto_min"], errors="coerce"
    )
    temperature = pd.to_numeric(
        data["temp_sat_C"], errors="coerce"
    )
    saturation = pd.to_numeric(
        data["tiempo_sat_min"], errors="coerce"
    )

    q1 = time.quantile(0.25)
    q3 = time.quantile(0.75)
    iqr = q3 - q1

    data["flag_tiempo_atipico"] = (
        (time < q1 - 1.5 * iqr)
        | (time > q3 + 1.5 * iqr)
    )

    data["flag_temperatura_faltante"] = (
        temperature.isna()
    )

    # Review threshold, not an automatic rejection criterion.
    data["flag_temperatura_baja"] = (
        temperature.notna() & (temperature < 580)
    )

    data["flag_saturacion_no_positiva"] = (
        saturation.notna() & (saturation <= 0)
    )

    # Relative difference between recorded and summed weights
    recorded_weight = pd.to_numeric(
        data["peso_carga_kg"], errors="coerce"
    )
    summed_weight = pd.to_numeric(
        data["peso_rollos_kg"], errors="coerce"
    )

    data["diferencia_peso_pct"] = (
        100
        * (summed_weight - recorded_weight).abs()
        / recorded_weight.where(recorded_weight > 0)
    )

    
    # Relative difference between recorded and summed weights
    recorded_weight = pd.to_numeric(
        data["peso_carga_kg"], errors="coerce"
    )
    summed_weight = pd.to_numeric(
        data["peso_rollos_kg"], errors="coerce"
    )

    data["diferencia_peso_pct"] = (
        100
        * (summed_weight - recorded_weight).abs()
        / recorded_weight.where(recorded_weight > 0)
    )

    # Exploratory threshold: 1%, pending industrial validation
    data["flag_peso_inconsistente"] = (
        data["diferencia_peso_pct"].gt(1)
        | data["diferencia_peso_pct"].isna()
    )



    flag_columns = [
        col for col in data.columns
        if col.startswith("flag_")
    ]

    data["requiere_revision"] = data[flag_columns].any(axis=1)

    data.to_csv(
        output_dir / "load_quality_audit.csv",
        index=False,
    )

    summary = data[flag_columns].sum().sort_values(
        ascending=False
    )
    summary.to_csv(
        output_dir / "quality_summary.csv",
        header=["n_cargas"],
    )

    return data
