import numpy as np
import pandas as pd
import pytest

from src.statistical_analysis import run_statistical_analysis


def sample_loads(n=40):
    rng = np.random.default_rng(123)
    return pd.DataFrame({
        "carga": [f"C{i:03d}" for i in range(n)],
        "fecha_produccion": pd.date_range("2025-03-01", periods=n, freq="D"),
        "tiempo_neto_min": 2200 + rng.normal(0, 150, n),
        "peso_carga_kg": rng.normal(70000, 3000, n),
        "n_rollos": rng.integers(2, 7, n),
        "n_familias": rng.integers(1, 4, n),
    })


def test_reports_are_generated_without_target_leakage(tmp_path):
    data = sample_loads()
    data.loc[0, "peso_carga_kg"] = np.nan
    result = run_statistical_analysis(data, tmp_path)
    assert result["n_loads"] == len(data)
    assert "tiempo_neto_min" not in result["component_coefficients"].index
    assert result["explained_variance"]["varianza_explicada"].sum() == pytest.approx(1.0)
    for name in [
        "predictor_missingness.csv", "spearman_train.csv", "correlation_with_target.csv",
        "pca_explained_variance.csv", "pca_component_coefficients.csv", "pca_scores_train.csv",
        "spearman_heatmap.png", "pca_explained_variance.png", "pca_projection.png",
    ]:
        assert (tmp_path / name).is_file()


def test_duplicate_loads_are_rejected(tmp_path):
    data = sample_loads()
    data.loc[1, "carga"] = data.loc[0, "carga"]
    with pytest.raises(ValueError, match="duplicated"):
        run_statistical_analysis(data, tmp_path)


def test_constant_predictor_is_not_included_in_pca(tmp_path):
    data = sample_loads()
    data["n_familias"] = 1
    result = run_statistical_analysis(data, tmp_path)
    assert "n_familias" not in result["pca_predictors"]
    assert "n_familias" in result["correlation_with_target"]["variable"].values
