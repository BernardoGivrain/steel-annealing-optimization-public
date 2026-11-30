import numpy as np
import pandas as pd
import pytest

from src.rsm_analysis import run_rsm_comparison


def sample_data(n=120):
    rng = np.random.default_rng(123)
    weight = rng.normal(70000, 5000, n)
    rolls = rng.integers(2, 7, n)
    duration = 1900 + 0.005 * weight + 20 * rolls + rng.normal(0, 65, n)
    duration[5] = 8000  # unusually long cycle
    return pd.DataFrame({
        "carga": [f"C{i:03d}" for i in range(n)],
        "fecha_produccion": pd.date_range("2025-03-01", periods=n, freq="D"),
        "tiempo_neto_min": duration,
        "peso_carga_kg": weight,
        "n_rollos": rolls,
        "n_familias": rng.integers(1, 3, n),
        "horno": rng.choice(["H1", "H2"], n),
        "familia_dominante": rng.choice(["A", "B"], n),
    })


def test_generates_reports(tmp_path):
    report = run_rsm_comparison(sample_data(), tmp_path)
    assert len(report["folds"]) == 16
    assert len(report["summary"]) == 4
    assert report["n_rsm_training"] < 120
    for filename in ["rsm_cv_folds.csv", "rsm_cv_summary.csv", "rsm_coefficients.csv"]:
        assert (tmp_path / filename).is_file()


def test_rejects_duplicate_loads(tmp_path):
    data = sample_data()
    data.loc[1, "carga"] = data.loc[0, "carga"]
    with pytest.raises(ValueError, match="duplicated"):
        run_rsm_comparison(data, tmp_path)


def test_rejects_invalid_dates(tmp_path):
    data = sample_data()
    data.loc[0, "fecha_produccion"] = None
    with pytest.raises(ValueError, match="dates"):
        run_rsm_comparison(data, tmp_path)
