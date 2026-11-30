
import pandas as pd
import pytest

from src.steel_compatibility_audit import (
    audit_steel_compatibility,
)


def sample_data():
    rows = [
        ("L1", "M1", "A", "CS", "33", "1"),
        ("L1", "M2", "B", "CS", "33", "1"),
        ("L2", "M3", "A", "CS", "33", "2"),
        ("L3", "M4", "A", "CS", "33", "1"),
        ("L3", "M5", "C", "MS", "33", "1"),
        ("L4", "M6", "A", "CS", "33", "2"),
        ("L4", "M7", "B", "CS", "34", "2"),
        ("L5", "M8", "A", "CS", "33", "1"),
        ("L5", "M8", "B", "CS", "33", "1"),
    ]

    raw = pd.DataFrame(
        rows,
        columns=[
            "RH- Carga",
            "Material",
            "RH-Acero",
            "RH-Familia acero",
            "RH- Práctica",
            "RH- Horno",
        ],
    )

    train = pd.DataFrame({
        "carga": [
            "L1", "L2", "L3", "L4", "L5"
        ]
    })

    return raw, train


def test_audit_flags_and_files(tmp_path):
    raw, train = sample_data()

    report = audit_steel_compatibility(
        raw, train, tmp_path
    )

    status = (
        report["composition"]
        .set_index("carga")["estado_auditoria"]
    )

    assert status.to_dict() == {
        "L1": "revisar_codigos",
        "L2": "un_codigo_registrado",
        "L3": "revisar_familias",
        "L4": "revisar_practicas",
        "L5": "revisar_datos",
    }

    assert len(report["conflicts"]) == 1

    ab = report["cooccurrence"].query(
        "acero_a == 'A' and acero_b == 'B'"
    )

    assert ab["n_cargas_compartidas"].tolist() == [1]

    assert (
        tmp_path / "composition_by_load_train.csv"
    ).exists()

    assert (
        tmp_path / "steel_code_furnace_coverage_train.csv"
    ).exists()


def test_rejects_missing_training_load(tmp_path):
    raw, train = sample_data()
    train.loc[0, "carga"] = "UNKNOWN"

    with pytest.raises(
        ValueError, match="No se encontraron"
    ):
        audit_steel_compatibility(
            raw, train, tmp_path
        )


def test_does_not_use_test_loads(tmp_path):
    raw, train = sample_data()
    train = train.iloc[:1]

    report = audit_steel_compatibility(
        raw, train, tmp_path
    )

    assert (
        report["composition"]["carga"].tolist()
        == ["L1"]
    )

    assert len(report["coverage"]) == 2
