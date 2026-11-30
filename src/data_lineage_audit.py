
"""Non-destructive audit of the industrial load-material aggregation pipeline.

Identifies potential data loss and contradictions without altering the source.
Outputs are confidential: keep under ignored results/.
"""

from pathlib import Path

import numpy as np
import pandas as pd


KEYS = ["RH- Carga", "Material"]

CHECK_FIELDS = [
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

LOAD_FIELDS = [
    "RH-Tiempo Neto carga",
    "RH- Peso Carga",
    "RH- Temperatura Saturacion",
    "RH- Tiempo Saturacion",
    "RH- Horno",
    "RH- Fecha Produccion",
]

NUMERIC_FIELDS = {
    "RH-Tiempo Neto carga",
    "RH- Peso Carga",
    "RH- Temperatura Saturacion",
    "RH- Tiempo Saturacion",
    "TDM- Peso de Salida",
    "RH- Espesor",
    "RH- Ancho",
}


def _canonical(series, col):
    """Normalize values for comparison."""

    if col == "RH- Fecha Produccion":
        return pd.to_datetime(
            series, errors="coerce"
        ).astype("string")

    if col in NUMERIC_FIELDS:
        return pd.to_numeric(
            series, errors="coerce"
        )

    return series.astype("string").str.strip()


def _value_count(series, col):
    """Count distinct valid values after normalization."""

    return int(
        _canonical(series, col)
        .dropna()
        .nunique()
    )


def run_data_lineage_audit(
    raw: pd.DataFrame,
    loads: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Audit the current aggregation pipeline without changing inputs.

    Reports:
    - Missing load/material identifiers.
    - Duplicate load-material pairs.
    - Contradictory duplicate records.
    - Inconsistent values within loads.
    """

    required = set(KEYS + CHECK_FIELDS)

    missing = sorted(
        required - set(raw.columns)
    )

    if missing:
        raise ValueError(
            f"Missing raw columns: {missing}"
        )

    if "carga" not in loads.columns:
        raise ValueError(
            "Missing loads column: carga"
        )

    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 1. Work on a copy of the original dataset.
    data = raw.copy()

    data[KEYS] = data[KEYS].astype("string")

    # Excel header is on row 2, so data starts on row 3.
    data["fila_excel_aprox"] = (
        np.arange(len(data)) + 3
    )

    # 2. Identify missing identifiers.
    missing_carga = data[
        "RH- Carga"
    ].isna()

    missing_material = data[
        "Material"
    ].isna()

    missing_keys = (
        missing_carga | missing_material
    )

    valid = data.loc[
        ~missing_keys
    ].copy()

    # 3. Replay the existing deduplication.
    duplicate_mask = valid.duplicated(
        KEYS,
        keep="first",
    )

    retained = valid.loc[
        ~duplicate_mask
    ].copy()

    duplicated = valid.loc[
        valid.duplicated(
            KEYS,
            keep=False,
        )
    ].copy()

    # 4. Audit repeated load-material pairs.
    pair_issues = []

    for (carga, material), grp in duplicated.groupby(
        KEYS,
        sort=False,
    ):

        conflicting = [
            col
            for col in CHECK_FIELDS
            if _value_count(
                grp[col], col
            ) > 1
        ]

        pair_issues.append({
            "carga": carga,
            "material": material,
            "n_filas": len(grp),
            "filas_excel_aprox": ";".join(
                map(
                    str,
                    grp["fila_excel_aprox"],
                )
            ),
            "n_campos_contradictorios": len(
                conflicting
            ),
            "campos_contradictorios": ";".join(
                conflicting
            ),
            "tipo": (
                "contradictorio"
                if conflicting
                else "sin_contradiccion_detectada"
            ),
        })

    pairs = pd.DataFrame(
        pair_issues,
        columns=[
            "carga",
            "material",
            "n_filas",
            "filas_excel_aprox",
            "n_campos_contradictorios",
            "campos_contradictorios",
            "tipo",
        ],
    )

    # 5. Audit fields expected to be consistent
    # across materials belonging to the same load.
    load_issues = []

    for carga, grp in retained.groupby(
        "RH- Carga",
        sort=False,
    ):

        row = {
            "carga": carga,
            "n_materiales": len(grp),
        }

        for col in LOAD_FIELDS:
            row[
                f"n_valores_{col}"
            ] = _value_count(
                grp[col], col
            )

        row["conflicto_campo_carga"] = any(
            row[
                f"n_valores_{col}"
            ] > 1
            for col in LOAD_FIELDS
        )

        dates = _canonical(
            grp["RH- Fecha Produccion"],
            "RH- Fecha Produccion",
        )

        row["sin_fecha_valida"] = (
            dates.dropna().nunique() != 1
        )

        times = pd.to_numeric(
            grp["RH-Tiempo Neto carga"],
            errors="coerce",
        ).dropna().unique()

        row["tiempo_no_valido"] = (
            len(times) != 1
            or (
                len(times) == 1
                and float(times[0]) <= 0
            )
        )

        load_issues.append(row)

    conflicts = pd.DataFrame(
        load_issues
    )

    # 6. Generate a traceable summary.
    summary = pd.DataFrame([{
        "filas_originales": len(data),

        "filas_sin_carga": int(
            missing_carga.sum()
        ),

        "filas_sin_material": int(
            missing_material.sum()
        ),

        "filas_sin_alguna_clave": int(
            missing_keys.sum()
        ),

        "filas_con_claves": len(valid),

        "filas_duplicadas_descartadas": int(
            duplicate_mask.sum()
        ),

        "pares_carga_material_retenidos": len(
            retained
        ),

        "pares_repetidos": len(pairs),

        "pares_repetidos_con_conflictos": int(
            (
                pairs["tipo"] == "contradictorio"
            ).sum()
        ),

        "cargas_distintas_tras_deduplicar": (
            retained["RH- Carga"].nunique()
        ),

        "cargas_en_agregado": len(loads),

        "cargas_conflicto_campo": int(
            conflicts[
                "conflicto_campo_carga"
            ].sum()
        ),

        "cargas_sin_fecha_unica_valida": int(
            conflicts[
                "sin_fecha_valida"
            ].sum()
        ),

        "cargas_tiempo_no_valido": int(
            conflicts[
                "tiempo_no_valido"
            ].sum()
        ),
    }])

    # 7. Internal consistency checks.
    if int(
        summary.loc[
            0,
            "cargas_distintas_tras_deduplicar",
        ]
    ) != len(loads):
        raise AssertionError(
            "Aggregate load count disagrees "
            "with raw grouping"
        )

    if len(loads) != (
        loads["carga"]
        .astype("string")
        .nunique()
    ):
        raise AssertionError(
            "Aggregated loads contain duplicate keys"
        )

    if len(valid) != (
        len(retained)
        + int(duplicate_mask.sum())
    ):
        raise AssertionError(
            "Deduplication accounting "
            "does not reconcile"
        )

    if len(data) != (
        len(valid)
        + int(missing_keys.sum())
    ):
        raise AssertionError(
            "Missing-key accounting "
            "does not reconcile"
        )

    # 8. Export results.
    summary.to_csv(
        out / "lineage_summary.csv",
        index=False,
    )

    pairs.to_csv(
        out / "duplicate_pair_audit.csv",
        index=False,
    )

    conflicts.to_csv(
        out / "load_field_conflicts.csv",
        index=False,
    )

    return {
        "summary": summary,
        "duplicate_pairs": pairs,
        "load_conflicts": conflicts,
    }
