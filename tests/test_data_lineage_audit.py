

import pandas as pd
import pytest

from src.data_lineage_audit import (
    run_data_lineage_audit,
)


def source():
    return pd.DataFrame({
        "RH- Carga": [
            "10", "10", "10", "20", "20", None
        ],
        "Material": [
            "A", "A", "B", "C", "D", "E"
        ],
        "RH-Tiempo Neto carga": [
            100, 101, 100, 200, 200, 10
        ],
        "RH- Peso Carga": [
            2000, 2000, 2000, 3000, 3000, 50
        ],
        "RH- Temperatura Saturacion": [
            1200
        ] * 6,
        "RH- Tiempo Saturacion": [
            50
        ] * 6,
        "RH- Horno": [
            1, 1, 1, 2, 3, 4
        ],
        "RH-Familia acero": [
            "X"
        ] * 6,
        "TDM- Peso de Salida": [
            1000, 1000, 1000, 1500, 1500, 50
        ],
        "RH- Espesor": [
            1
        ] * 6,
        "RH- Ancho": [
            900
        ] * 6,
        "RH- Fecha Produccion": [
            "2025-01-01"
        ] * 6,
    })


def test_lineage_counts_conflicts_and_files(
    tmp_path,
):
    raw = source()

    loads = pd.DataFrame({
        "carga": ["10", "20"]
    })

    report = run_data_lineage_audit(
        raw,
        loads,
        tmp_path,
    )

    summary = report["summary"].iloc[0]

    assert summary["filas_originales"] == 6

    assert (
        summary["filas_sin_alguna_clave"]
        == 1
    )

    assert (
        summary["filas_duplicadas_descartadas"]
        == 1
    )

    assert (
        summary["pares_carga_material_retenidos"]
        == 4
    )

    assert (
        summary["cargas_distintas_tras_deduplicar"]
        == 2
    )

    assert (
        summary["pares_repetidos_con_conflictos"]
        == 1
    )

    assert (
        summary["cargas_conflicto_campo"]
        == 1
    )

    assert len(
        report["duplicate_pairs"]
    ) == 1

    assert (
        "RH-Tiempo Neto carga"
        in report[
            "duplicate_pairs"
        ].iloc[0]["campos_contradictorios"]
    )

    for name in (
        "lineage_summary.csv",
        "duplicate_pair_audit.csv",
        "load_field_conflicts.csv",
    ):
        assert (
            tmp_path / name
        ).exists()


def test_audit_does_not_change_source(tmp_path):
    raw = source()

    before = raw.copy(deep=True)

    run_data_lineage_audit(
        raw,
        pd.DataFrame({
            "carga": ["10", "20"]
        }),
        tmp_path,
    )

    pd.testing.assert_frame_equal(
        raw,
        before,
    )


def test_audit_rejects_missing_columns(
    tmp_path,
):
    raw = source().drop(
        columns=["Material"]
    )

    with pytest.raises(
        ValueError,
        match="Missing raw columns",
    ):
        run_data_lineage_audit(
            raw,
            pd.DataFrame({
                "carga": ["10"]
            }),
            tmp_path,
        )
