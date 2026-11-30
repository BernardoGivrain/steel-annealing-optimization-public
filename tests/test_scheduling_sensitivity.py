
import numpy as np
import pandas as pd
import pytest

from src.scheduling_sensitivity import (
    run_scheduling_sensitivity,
)


@pytest.fixture
def sample():
    loads = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "duracion_min": [5.0, 4.0, 3.0],
        "horno_actual": ["1", "1", "2"],
    })

    options = pd.DataFrame({
        "carga": [
            "C1", "C1", "C2", "C2", "C3"
        ],
        "horno": [
            "1", "2", "1", "2", "2"
        ],
        "duracion_min": [
            5.0, 5.0, 4.0, 4.0, 3.0
        ],
        "es_horno_actual": [
            True, False, True, False, True
        ],
    })

    return loads, options


def test_no_reassignments(sample, tmp_path):
    result = run_scheduling_sensitivity(
        *sample,
        tmp_path,
        max_changes=0,
    )

    row = result["summary"].iloc[0]

    assert row["reasignaciones_realizadas"] == 0
    assert row["cmax_restringido_min"] == pytest.approx(9)
    assert row["reduccion_simulada_pct"] == pytest.approx(0)


def test_one_reassignment(sample, tmp_path):
    result = run_scheduling_sensitivity(
        *sample,
        tmp_path,
        max_changes=1,
    )

    row = result["summary"].iloc[0]

    assert row["reasignaciones_realizadas"] <= 1
    assert row["cmax_restringido_min"] == pytest.approx(7)
    assert bool(row["optimalidad_demostrada"])


def test_default_limit_is_25(sample, tmp_path):
    result = run_scheduling_sensitivity(
        *sample,
        tmp_path,
    )

    row = result["summary"].iloc[0]

    assert row["max_reasignaciones"] == 25
    assert row["reasignaciones_realizadas"] <= 25


def test_work_is_conserved(sample, tmp_path):
    result = run_scheduling_sensitivity(
        *sample,
        tmp_path,
        max_changes=1,
    )

    row = result["summary"].iloc[0]

    assert row["trabajo_total_min"] == pytest.approx(12)

    assert result["assignments"][
        "duracion_min"
    ].sum() == pytest.approx(12)

    assert result["workloads"][
        "milp_min"
    ].sum() == pytest.approx(12)


def test_unique_loads(sample, tmp_path):
    result = run_scheduling_sensitivity(
        *sample,
        tmp_path,
        max_changes=1,
    )

    assignments = result["assignments"]

    assert len(assignments) == 3
    assert assignments["carga"].is_unique
    assert assignments["reasignada"].sum() <= 1


def test_rejects_negative_limit(sample, tmp_path):
    with pytest.raises(
        ValueError,
        match="max_changes",
    ):
        run_scheduling_sensitivity(
            *sample,
            tmp_path,
            max_changes=-1,
        )


def test_rejects_non_integer_limit(
    sample, tmp_path
):
    with pytest.raises(
        ValueError,
        match="max_changes",
    ):
        run_scheduling_sensitivity(
            *sample,
            tmp_path,
            max_changes=2.5,
        )


def test_output_files(sample, tmp_path):
    run_scheduling_sensitivity(
        *sample,
        tmp_path,
        max_changes=1,
    )

    filenames = [
        "sensitivity_comparison.csv",
        "sensitivity_assignments.csv",
        "sensitivity_workloads.csv",
        "milp/milp_summary.csv",
        "milp/milp_assignments.csv",
        "milp/milp_workloads.csv",
    ]

    for name in filenames:
        assert (tmp_path / name).is_file()
