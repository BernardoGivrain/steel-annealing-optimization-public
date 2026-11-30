
import pandas as pd
import pytest

from src.scheduling_problem import (
    build_scheduling_problem,
)


@pytest.fixture
def sample():
    train = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "horno": [1, 1, 2],
        "tiempo_neto_min": [120, 90, 60],
    })

    candidates = pd.DataFrame({
        "carga": ["C1", "C1", "C2", "C3"],
        "horno": ["1", "2", "1", "2"],
        "horno_actual": ["1", "1", "1", "2"],
        "es_horno_actual": [
            True, False, True, True
        ],
        "tipo_opcion": [
            "historica_con_soporte",
            "alternativa_observada",
            "historica_sin_umbral",
            "historica_con_soporte",
        ],
    })

    return train, candidates


def test_historical_mode_and_cmax(
    sample, tmp_path
):
    train, candidates = sample

    result = build_scheduling_problem(
        train,
        candidates,
        tmp_path,
    )

    assert len(result["loads"]) == 3
    assert len(result["options"]) == 3

    assert (
        result["summary"][
            "cmax_referencia_min"
        ].iloc[0]
        == 210
    )

    assert set(
        result["historical_workload"][
            "tiempo_asignado_min"
        ]
    ) == {60, 210}


def test_exploratory_keeps_alternatives(
    sample, tmp_path
):
    train, candidates = sample

    result = build_scheduling_problem(
        train,
        candidates,
        tmp_path,
        scenario="exploratory",
    )

    assert len(result["options"]) == 4

    assert (
        result["summary"][
            "cmax_referencia_min"
        ].iloc[0]
        == 210
    )


def test_rejects_unknown_load(
    sample, tmp_path
):
    train, candidates = sample

    candidates.loc[0, "carga"] = "X"

    with pytest.raises(
        ValueError,
        match="ausentes",
    ):
        build_scheduling_problem(
            train,
            candidates,
            tmp_path,
        )


def test_rejects_duplicate_arc(
    sample, tmp_path
):
    train, candidates = sample

    candidates = pd.concat(
        [
            candidates,
            candidates.iloc[[0]],
        ],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicadas",
    ):
        build_scheduling_problem(
            train,
            candidates,
            tmp_path,
        )


def test_rejects_invalid_duration(
    sample, tmp_path
):
    train, candidates = sample

    train.loc[
        0, "tiempo_neto_min"
    ] = -1

    with pytest.raises(
        ValueError,
        match="positivo",
    ):
        build_scheduling_problem(
            train,
            candidates,
            tmp_path,
        )


def test_rejects_inconsistent_historical_furnace(
    sample, tmp_path
):
    train, candidates = sample

    candidates.loc[
        0, "horno_actual"
    ] = "9"

    with pytest.raises(
        ValueError,
        match="difiere",
    ):
        build_scheduling_problem(
            train,
            candidates,
            tmp_path,
        )


def test_rejects_missing_historical_option(
    sample, tmp_path
):
    train, candidates = sample

    # C1 conserva su alternativa,
    # pero pierde su horno histórico.
    candidates = candidates.loc[
        ~(
            (candidates["carga"] == "C1")
            & (candidates["horno"] == "1")
        )
    ]

    with pytest.raises(
        ValueError,
        match="exactamente una",
    ):
        build_scheduling_problem(
            train,
            candidates,
            tmp_path,
        )


def test_exports_all_files(
    sample, tmp_path
):
    train, candidates = sample

    build_scheduling_problem(
        train,
        candidates,
        tmp_path,
    )

    filenames = (
        "scheduling_loads.csv",
        "scheduling_options.csv",
        "historical_workload.csv",
        "scheduling_assumptions.csv",
    )

    for name in filenames:
        assert (tmp_path / name).exists()
