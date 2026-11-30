
import numpy as np
import pandas as pd
import pytest

from src.model_diagnostics import run_training_diagnostics

def sample_training_data(n=60):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "carga": [f"C{i:03}" for i in range(n)],
        "fecha_produccion": pd.date_range(
            "2025-03-01", periods=n, freq="D"
        ),
        "tiempo_neto_min": (
            2200 + rng.normal(0, 100, n)
        ),
        "peso_carga_kg": rng.normal(
            70000, 4000, n
        ),
        "n_rollos": rng.integers(2, 6, n),
        "n_familias": rng.integers(1, 3, n),
        "horno": rng.choice(["A", "B"], n),
        "familia_dominante": rng.choice(
            ["F1", "F2"], n
        ),
    })

def test_diagnostics_generates_reports(tmp_path):
    report = run_training_diagnostics(
        sample_training_data(),
        tmp_path,
    )

    assert len(report["folds"]) == 16

    assert (
        tmp_path / "train_outliers.csv"
    ).exists()

    assert (
        tmp_path / "monthly_target_summary.csv"
    ).exists()

    assert (
        tmp_path / "cv_fold_diagnostics.csv"
    ).exists()

def test_diagnostics_rejects_invalid_dates(tmp_path):
    data = sample_training_data()
    data.loc[0, "fecha_produccion"] = None

    with pytest.raises(ValueError, match="dates"):
        run_training_diagnostics(data, tmp_path)