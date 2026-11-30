
import pandas as pd
import pytest

from src.scheduling_benchmark import (
    run_scheduling_benchmark,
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

    milp_assignments = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "horno": ["2", "1", "2"],
        "duracion_min": [5.0, 4.0, 3.0],
    })

    milp_summary = pd.DataFrame([{
        "max_changes": 1,
        "cmax_milp_min": 8.0,
        "cmax_historico_min": 9.0,
        "optimalidad_demostrada": True,
    }])

    milp_report = {
        "assignments": milp_assignments,
        "summary": milp_summary,
    }

    return loads, options, milp_report


def test_benchmark_outputs(sample, tmp_path):
    loads, options, milp = sample

    report = run_scheduling_benchmark(
        loads,
        options,
        milp,
        tmp_path,
        seeds=[0, 1],
        max_changes=1,
        ga_parameters={
            "population_size": 12,
            "generations": 10,
            "elite_count": 2,
        },
        sa_parameters={
            "iterations": 100,
        },
    )

    runs = report["runs"]

    assert len(runs) == 4
    assert set(runs["metodo"]) == {"GA", "SA"}
    assert (runs["reasignaciones"] <= 1).all()
    assert (runs["cmax_min"] <= 9.0).all()

    assert (
        report["milp_cmax_min"] == 8.0
    )

    assert (
        tmp_path / "benchmark_runs.csv"
    ).exists()

    assert (
        tmp_path / "benchmark_summary.csv"
    ).exists()


def test_rejects_different_k(sample, tmp_path):
    loads, options, milp = sample

    with pytest.raises(
        ValueError,
        match="otro K",
    ):
        run_scheduling_benchmark(
            loads,
            options,
            milp,
            tmp_path,
            seeds=[0],
            max_changes=2,
        )


def test_rejects_repeated_seeds(sample, tmp_path):
    loads, options, milp = sample

    with pytest.raises(
        ValueError,
        match="seeds",
    ):
        run_scheduling_benchmark(
            loads,
            options,
            milp,
            tmp_path,
            seeds=[0, 0],
            max_changes=1,
        )
