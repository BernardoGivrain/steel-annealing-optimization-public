
import pandas as pd
import pytest

from src.scheduling_baselines import (
    run_scheduling_baselines,
)


@pytest.fixture
def inputs():
    loads = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "duracion_min": [5, 4, 3],
        "horno_actual": ["1", "1", "2"],
    })

    options = pd.DataFrame({
        "carga": ["C1", "C1", "C2", "C2", "C3"],
        "horno": ["1", "2", "1", "2", "2"],
        "duracion_min": [5, 5, 4, 4, 3],
        "es_horno_actual": [
            True, False, True, False, True
        ],
    })

    return loads, options


def test_reference_and_heuristic(inputs, tmp_path):
    result = run_scheduling_baselines(
        *inputs, tmp_path
    )

    summary = result["summary"].iloc[0]

    assert summary["cmax_historico_min"] == 9
    assert summary["cmax_lpt_min"] == 7
    assert len(result["assignments"]) == 6


def test_eligibility(inputs, tmp_path):
    loads, options = inputs

    result = run_scheduling_baselines(
        loads, options, tmp_path
    )

    assigned = result["assignments"].query(
        "metodo == 'lpt'"
    )

    actual_pairs = set(
        zip(assigned["carga"], assigned["horno"])
    )

    allowed_pairs = set(
        zip(options["carga"], options["horno"])
    )

    assert actual_pairs <= allowed_pairs


def test_duplicate(inputs, tmp_path):
    loads, options = inputs

    duplicated = pd.concat(
        [options, options.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError, match="duplicadas"
    ):
        run_scheduling_baselines(
            loads, duplicated, tmp_path
        )


def test_duration_mismatch(inputs, tmp_path):
    loads, options = inputs

    invalid = options.copy()
    invalid.loc[0, "duracion_min"] = 100

    with pytest.raises(
        ValueError, match="Duraciones distintas"
    ):
        run_scheduling_baselines(
            loads, invalid, tmp_path
        )


def test_missing_historical(inputs, tmp_path):
    loads, options = inputs

    invalid = options.loc[
        ~(
            (options["carga"] == "C1")
            & (options["horno"] == "1")
        )
    ]

    with pytest.raises(
        ValueError, match="exactamente"
    ):
        run_scheduling_baselines(
            loads, invalid, tmp_path
        )


def test_files(inputs, tmp_path):
    run_scheduling_baselines(
        *inputs, tmp_path
    )

    filenames = (
        "baseline_assignments.csv",
        "baseline_workloads.csv",
        "baseline_comparison.csv",
    )

    assert all(
        (tmp_path / name).is_file()
        for name in filenames
    )
