
import pandas as pd
import pytest

from src.eda import run_eda


def test_eda_generates_reports(tmp_path):
    sample = pd.DataFrame({
        "carga": ["101", "102", "103"],
        "tiempo_neto_min": [500, 600, 550],
        "peso_carga_kg": [3000, 4000, 3500],
        "n_rollos": [2, 3, 2],
        "espesor_ponderado_mm": [1.5, 2.0, 1.8],
        "ancho_ponderado_mm": [1000, 1200, 1100],
        "temp_sat_C": [670, 680, None],
        "tiempo_sat_min": [300, 350, 320],
        "horno": [1, 2, 1],
    })

    output = tmp_path / "eda"
    report = run_eda(sample, output)

    assert report["n_loads"] == 3
    assert report["n_furnaces"] == 2

    assert (output / "descriptive_statistics.csv").exists()
    assert (output / "missing_values.csv").exists()
    assert (output / "spearman_correlations.csv").exists()
    assert (output / "01_time_distribution.png").exists()
    assert (output / "02_weight_vs_time.png").exists()
    assert (output / "03_furnace_comparison.png").exists()
    assert (output / "04_correlations.png").exists()


def test_eda_rejects_missing_columns(tmp_path):
    incomplete = pd.DataFrame({
        "carga": ["101"],
        "tiempo_neto_min": [500],
    })

    with pytest.raises(ValueError, match="Missing EDA columns"):
        run_eda(incomplete, tmp_path)
