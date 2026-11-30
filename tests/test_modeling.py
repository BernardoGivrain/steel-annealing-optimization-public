
import numpy as np
import pandas as pd
import pytest

from src.modeling import run_modeling

def sample_data(n=60):
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "carga": [f"C{i:03}" for i in range(n)],
        "fecha_produccion": pd.date_range(
            "2025-03-01", periods=n, freq="D"
        ),
        "tiempo_neto_min": (
            1800 + rng.normal(0, 60, n)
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

def test_modeling_creates_outputs(tmp_path):
    data = sample_data()

    report = run_modeling(
        data.iloc[:48],
        data.iloc[48:],
        tmp_path,
    )

    assert len(report["cv"]) == 4

    for filename in [
        "cv_model_comparison.csv",
        "test_metrics.csv",
        "test_predictions.csv",
        "best_model.joblib",
    ]:
        assert (tmp_path / filename).exists()

    predictions = pd.read_csv(
        tmp_path / "test_predictions.csv"
    )

    assert len(predictions) == 12

def test_modeling_rejects_overlap(tmp_path):
    data = sample_data()

    with pytest.raises(ValueError, match="overlap"):
        run_modeling(
            data.iloc[:48],
            data.iloc[47:],
            tmp_path,
        )

def test_modeling_rejects_wrong_chronology(tmp_path):
    data = sample_data()

    train = data.iloc[:48].copy()
    test = data.iloc[48:].copy()

    test.loc[
        test.index[0], "fecha_produccion"
    ] = "2025-03-01"

    with pytest.raises(ValueError, match="chronology"):
        run_modeling(train, test, tmp_path)