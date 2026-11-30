"""Pruebas rapidas del generador de figuras (sin usar datos industriales)."""
import pandas as pd
import pytest
from src.report_figures import EXPECTED, _csv


def test_expected_figures_are_ten_unique_files():
    assert len(EXPECTED) == 10
    assert len(set(EXPECTED)) == 10
    assert all(name.endswith(".png") for name in EXPECTED)


def test_csv_fails_if_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        _csv(tmp_path / "missing.csv")


def test_csv_validates_columns(tmp_path):
    path = tmp_path / "source.csv"
    pd.DataFrame({"valor": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="Columnas ausentes"):
        _csv(path, ("faltante",))
    assert _csv(path, ("valor",))["valor"].iloc[0] == 1
