
import pandas as pd
import pytest

from src.predictive_error_analysis import (
    run_predictive_error_analysis,
)


def test_known_errors(tmp_path):
    data = pd.DataFrame({
        "carga": ["A", "B", "C"],
        "tiempo_neto_min": [
            2000, 2300, 2700
        ],
        "prediccion_min": [
            2100, 2200, 2400
        ],
    })

    report = run_predictive_error_analysis(
        data,
        tmp_path,
    )

    summary = report["summary"].iloc[0]

    # Residuos: -100, +100, +300.
    assert summary[
        "sesgo_medio_min"
    ] == pytest.approx(100)

    assert summary[
        "mae_min"
    ] == pytest.approx(500 / 3)

    assert summary[
        "porcentaje_error_hasta_120_min"
    ] == pytest.approx(200 / 3)

    assert len(report["segments"]) == 3

    assert (
        report["segments"]["n_cargas"].sum()
        == 3
    )

    assert (
        tmp_path / "mae_por_intervalo.png"
    ).exists()


def test_no_mutation_and_invalid(tmp_path):
    data = pd.DataFrame({
        "carga": ["A"],
        "tiempo_neto_min": [2000],
        "prediccion_min": [1900],
    })

    before = data.copy(deep=True)

    run_predictive_error_analysis(
        data,
        tmp_path,
    )

    pd.testing.assert_frame_equal(
        data,
        before,
    )

    duplicated = pd.concat(
        [data, data],
        ignore_index=True,
    )

    with pytest.raises(
        ValueError,
        match="duplicados",
    ):
        run_predictive_error_analysis(
            duplicated,
            tmp_path,
        )
