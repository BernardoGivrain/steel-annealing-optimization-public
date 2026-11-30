
import pandas as pd
import pytest

from src.optimization_readiness import (
    run_optimization_readiness,
)


def sample_data():
    n = 60

    return pd.DataFrame({
        "carga": [f"C{i:03d}" for i in range(n)],
        "tiempo_neto_min": [
            2000 + i for i in range(n)
        ],
        "peso_carga_kg": [
            60000 + 100 * i for i in range(n)
        ],
        "n_rollos": [3] * n,
        "n_familias": [1] * n,
        "horno": [
            "A" if i % 2 == 0 else "B"
            for i in range(n)
        ],
        "familia_dominante": [
            "F1" if i % 4 < 2 else "F2"
            for i in range(n)
        ],
    })


def test_generates_reports(tmp_path):
    report = run_optimization_readiness(
        sample_data(),
        tmp_path,
    )

    assert len(report["furnace"]) == 2
    assert len(report["coverage"]) == 4

    assert (
        report["furnace"]["n_cargas"].sum()
        == 60
    )

    assert (
        report["coverage"][
            "n_hornos_con_10_cargas"
        ] == 2
    ).all()

    assert (
        tmp_path / "decision_variable_inventory.csv"
    ).exists()

    assert (
        tmp_path / "furnace_summary_train.csv"
    ).exists()

    assert (
        tmp_path / "family_furnace_coverage.csv"
    ).exists()


def test_rejects_duplicate_loads(tmp_path):
    data = sample_data()
    data.loc[1, "carga"] = data.loc[0, "carga"]

    with pytest.raises(
        ValueError, match="duplicated"
    ):
        run_optimization_readiness(
            data, tmp_path
        )


def test_rejects_invalid_times(tmp_path):
    data = sample_data()
    data.loc[0, "tiempo_neto_min"] = -10

    with pytest.raises(
        ValueError, match="Invalid cycle times"
    ):
        run_optimization_readiness(
            data, tmp_path
        )
