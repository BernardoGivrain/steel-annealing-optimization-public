
import pandas as pd
import pytest

from src.scheduling_sa import run_scheduling_sa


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


def test_zero_changes(sample, tmp_path):
    result = run_scheduling_sa(
        *sample,
        tmp_path,
        max_changes=0,
        iterations=30,
    )

    summary = result["summary"].iloc[0]

    assert summary["cmax_sa_min"] == 9
    assert summary["n_reasignaciones"] == 0


def test_feasible_assignments_and_files(
    sample,
    tmp_path,
):
    result = run_scheduling_sa(
        *sample,
        tmp_path,
        max_changes=1,
        iterations=300,
        seed=7,
    )

    summary = result["summary"].iloc[0]

    assert summary["n_reasignaciones"] <= 1
    assert summary["cmax_sa_min"] <= 9

    selected = set(
        zip(
            result["assignments"]["carga"],
            result["assignments"]["horno"],
        )
    )

    allowed = set(
        zip(
            sample[1]["carga"],
            sample[1]["horno"],
        )
    )

    assert selected <= allowed

    assert (
        result["assignments"]["duracion_min"].sum()
        == 12
    )

    assert (
        result["workloads"]["sa_min"].sum()
        == 12
    )

    for filename in (
        "sa_assignments.csv",
        "sa_workloads.csv",
        "sa_summary.csv",
        "sa_convergence.csv",
    ):
        assert (tmp_path / filename).exists()


def test_reproducible(sample, tmp_path):
    first = run_scheduling_sa(
        *sample,
        tmp_path / "first",
        iterations=100,
        seed=9,
    )

    second = run_scheduling_sa(
        *sample,
        tmp_path / "second",
        iterations=100,
        seed=9,
    )

    assert (
        first["assignments"]["horno"].tolist()
        == second["assignments"]["horno"].tolist()
    )

    assert (
        first["convergence"][
            "mejor_cmax_min"
        ].tolist()
        == second["convergence"][
            "mejor_cmax_min"
        ].tolist()
    )


def test_invalid_parameters_and_options(
    sample,
    tmp_path,
):
    with pytest.raises(
        ValueError,
        match="max_changes",
    ):
        run_scheduling_sa(
            *sample,
            tmp_path,
            max_changes=-1,
        )

    duplicated = pd.concat(
        [
            sample[1],
            sample[1].iloc[[0]],
        ]
    )

    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        run_scheduling_sa(
            sample[0],
            duplicated,
            tmp_path,
        )
