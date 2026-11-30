
import pandas as pd
import pytest

from src.scheduling_milp import run_scheduling_milp


@pytest.fixture
def sample():
    loads = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "duracion_min": [5.0, 4.0, 3.0],
        "horno_actual": ["1", "1", "2"],
    })

    options = pd.DataFrame({
        "carga": ["C1", "C1", "C2", "C2", "C3"],
        "horno": ["1", "2", "1", "2", "2"],
        "duracion_min": [5.0, 5.0, 4.0, 4.0, 3.0],
        "es_horno_actual": [
            True, False, True, False, True
        ],
    })

    return loads, options


def test_optimum(sample, tmp_path):
    result = run_scheduling_milp(
        *sample,
        tmp_path,
    )

    summary = result["summary"].iloc[0]

    assert summary["cmax_historico_min"] == 9
    assert summary["cmax_milp_min"] == 7
    assert summary["optimalidad_demostrada"]

    assert (
        result["assignments"]["carga"].nunique()
        == 3
    )


def test_no_changes(sample, tmp_path):
    result = run_scheduling_milp(
        *sample,
        tmp_path,
        max_changes=0,
    )

    summary = result["summary"].iloc[0]

    assert summary["cmax_milp_min"] == 9
    assert summary["n_reasignaciones"] == 0


def test_one_change(sample, tmp_path):
    result = run_scheduling_milp(
        *sample,
        tmp_path,
        max_changes=1,
    )

    summary = result["summary"].iloc[0]

    assert summary["cmax_milp_min"] == 7
    assert summary["n_reasignaciones"] <= 1


def test_duplicate(sample, tmp_path):
    loads, options = sample

    duplicated = pd.concat(
        [options, options.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        run_scheduling_milp(
            loads,
            duplicated,
            tmp_path,
        )


def test_bad_duration(sample, tmp_path):
    loads, options = sample

    invalid = options.copy()
    invalid.loc[0, "duracion_min"] = 20

    with pytest.raises(
        ValueError,
        match="Duraciones distintas",
    ):
        run_scheduling_milp(
            loads,
            invalid,
            tmp_path,
        )


def test_missing_historical(sample, tmp_path):
    loads, options = sample

    with pytest.raises(
        ValueError,
        match="exactamente",
    ):
        run_scheduling_milp(
            loads,
            options.iloc[1:],
            tmp_path,
        )


def test_output_files(sample, tmp_path):
    run_scheduling_milp(
        *sample,
        tmp_path,
    )

    filenames = (
        "milp_assignments.csv",
        "milp_workloads.csv",
        "milp_summary.csv",
    )

    for filename in filenames:
        assert (tmp_path / filename).exists()


def test_invalid_max_changes(sample, tmp_path):
    with pytest.raises(
        ValueError,
        match="max_changes",
    ):
        run_scheduling_milp(
            *sample,
            tmp_path,
            max_changes=-1,
        )
