
import pandas as pd
import pytest

from src.assignment_baseline import (
    build_assignment_baseline,
)

@pytest.fixture
def sample_data():
    summary = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "codigos_acero": ["A", "A", "B"],
        "horno_actual": ["1", "2", "3"],
    })

    options = pd.DataFrame({
        "carga": ["C1", "C1", "C2"],
        "codigos_acero": ["A", "A", "A"],
        "horno_actual": ["1", "1", "2"],
        "horno": ["1", "2", "1"],
        "n_cargas": [12, 15, 12],
    })

    return options, summary

def test_recovers_historical_furnaces(
    sample_data, tmp_path
):
    options, summary = sample_data

    result = build_assignment_baseline(
        options, summary, tmp_path
    )

    candidates = result["candidates"]

    # Cada carga debe tener un horno histórico.
    counts = candidates.groupby("carga")[
        "es_horno_actual"
    ].sum()

    assert counts.eq(1).all()

    # C2 y C3 no tenían su horno original
    # en la tabla de opciones observadas.
    recovered = candidates.loc[
        candidates["tipo_opcion"]
        == "historica_sin_umbral"
    ]

    assert len(recovered) == 2

def test_no_duplicate_assignments(
    sample_data, tmp_path
):
    options, summary = sample_data

    result = build_assignment_baseline(
        options, summary, tmp_path
    )

    candidates = result["candidates"]

    assert not candidates.duplicated(
        ["carga", "horno"]
    ).any()

def test_load_without_alternatives_is_preserved(
    sample_data, tmp_path
):
    options, summary = sample_data

    result = build_assignment_baseline(
        options, summary, tmp_path
    )

    audit = result["summary"]

    c3 = audit.loc[
        audit["carga"] == "C3"
    ].iloc[0]

    assert c3["n_opciones"] == 1
    assert c3["n_alternativas"] == 0
    assert not c3["tiene_alternativas"]

def test_rejects_duplicate_options(
    sample_data, tmp_path
):
    options, summary = sample_data

    duplicated = pd.concat(
        [options, options.iloc[[0]]],
        ignore_index=True,
    )

    with pytest.raises(ValueError):
        build_assignment_baseline(
            duplicated, summary, tmp_path
        )

def test_rejects_inconsistent_steel_codes(
    sample_data, tmp_path
):
    options, summary = sample_data

    invalid = options.copy()
    invalid.loc[0, "codigos_acero"] = "X"

    with pytest.raises(ValueError):
        build_assignment_baseline(
            invalid, summary, tmp_path
        )

def test_creates_output_files(
    sample_data, tmp_path
):
    options, summary = sample_data

    build_assignment_baseline(
        options, summary, tmp_path
    )

    assert (
        tmp_path / "assignment_candidates.csv"
    ).exists()

    assert (
        tmp_path / "assignment_baseline_summary.csv"
    ).exists()