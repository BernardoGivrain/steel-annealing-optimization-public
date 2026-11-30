
import numpy as np
import pandas as pd
import pytest

from src.scheduling_ga import run_scheduling_ga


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


def test_zero_changes(sample, tmp_path):
    result = run_scheduling_ga(
        *sample,
        tmp_path,
        max_changes=0,
        generations=10,
        population_size=12,
    )

    row = result["summary"].iloc[0]

    assert row["cmax_ga_min"] == 9
    assert row["n_reasignaciones"] == 0


def test_one_change_finds_optimum(sample, tmp_path):
    result = run_scheduling_ga(
        *sample,
        tmp_path,
        max_changes=1,
        generations=15,
        population_size=20,
    )

    row = result["summary"].iloc[0]

    assert row["cmax_ga_min"] == 7
    assert row["n_reasignaciones"] <= 1


def test_valid_assignments(sample, tmp_path):
    loads, options = sample

    result = run_scheduling_ga(
        loads,
        options,
        tmp_path,
        max_changes=1,
        generations=8,
        population_size=12,
    )

    assignments = result["assignments"]

    assert len(assignments) == 3
    assert assignments["carga"].is_unique

    selected_pairs = set(
        zip(
            assignments["carga"],
            assignments["horno"],
        )
    )

    allowed_pairs = set(
        zip(
            options["carga"],
            options["horno"],
        )
    )

    assert selected_pairs <= allowed_pairs

    assert assignments["duracion_min"].sum() == 12

    assert np.isclose(
        result["workloads"]["ga_min"].sum(),
        12,
    )


def test_reproducible(sample, tmp_path):
    first = run_scheduling_ga(
        *sample,
        tmp_path / "first",
        seed=12,
        generations=10,
        population_size=12,
    )

    second = run_scheduling_ga(
        *sample,
        tmp_path / "second",
        seed=12,
        generations=10,
        population_size=12,
    )

    assert (
        first["assignments"]["horno"].tolist()
        == second["assignments"]["horno"].tolist()
    )

    assert (
        first["convergence"]["mejor_cmax_min"].tolist()
        == second["convergence"]["mejor_cmax_min"].tolist()
    )


def test_invalid_budget(sample, tmp_path):
    with pytest.raises(
        ValueError,
        match="max_changes",
    ):
        run_scheduling_ga(
            *sample,
            tmp_path,
            max_changes=-1,
        )


def test_duplicate_options(sample, tmp_path):
    loads, options = sample

    duplicated = pd.concat(
        [options, options.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        run_scheduling_ga(
            loads,
            duplicated,
            tmp_path,
        )


def test_bad_duration(sample, tmp_path):
    loads, options = sample

    invalid = options.copy()
    invalid.loc[0, "duracion_min"] = 18

    with pytest.raises(
        ValueError,
        match="Duraciones distintas",
    ):
        run_scheduling_ga(
            loads,
            invalid,
            tmp_path,
        )


def test_missing_historical(sample, tmp_path):
    loads, options = sample

    invalid = options.iloc[1:]

    with pytest.raises(
        ValueError,
        match="exactamente una",
    ):
        run_scheduling_ga(
            loads,
            invalid,
            tmp_path,
        )


def test_files(sample, tmp_path):
    run_scheduling_ga(
        *sample,
        tmp_path,
        generations=4,
        population_size=8,
    )

    filenames = [
        "ga_assignments.csv",
        "ga_workloads.csv",
        "ga_summary.csv",
        "ga_convergence.csv",
    ]

    for name in filenames:
        assert (tmp_path / name).is_file()
