
import pandas as pd
import pytest

from src.splitting import temporal_train_test_split


def sample_data():
    return pd.DataFrame({
        "carga": ["A", "B", "C", "D", "E"],
        "fecha_produccion": [
            "2025-03-05",
            "2025-03-01",
            "2025-03-04",
            "2025-03-02",
            "2025-03-03",
        ],
        "tiempo_neto_min": [
            500, 600, 550, 650, 575
        ],
    })


def test_temporal_order():
    train, test = temporal_train_test_split(
        sample_data(), 0.80
    )

    assert len(train) == 4
    assert len(test) == 1

    assert (
        train["fecha_produccion"].max()
        <= test["fecha_produccion"].min()
    )


def test_no_load_overlap():
    train, test = temporal_train_test_split(
        sample_data()
    )

    assert set(train["carga"]).isdisjoint(
        set(test["carga"])
    )


def test_duplicate_load_rejected():
    data = sample_data()
    data.loc[1, "carga"] = "A"

    with pytest.raises(
        ValueError, match="Duplicated load"
    ):
        temporal_train_test_split(data)


def test_invalid_date_rejected():
    data = sample_data()
    data.loc[0, "fecha_produccion"] = None

    with pytest.raises(
        ValueError, match="production dates"
    ):
        temporal_train_test_split(data)
