
import pandas as pd
import pytest
from src.data_processing import load_data, build_load_dataset


def test_load_data_reads_expected_columns(tmp_path):
    file_path = tmp_path / "sample.xlsx"

    sample = pd.DataFrame({
        "RH- Carga": [101, 101, 102],
        "RH-Tiempo Neto carga": [500, 500, 600],
        "RH- Peso Carga": [2000, 2000, 1500],
        "RH- Temperatura Saturacion": [1250, 1250, 1270],
        "RH- Tiempo Saturacion ": [300, 300, 350],
    })

    # The original workbook has its header on row 2.
    with pd.ExcelWriter(file_path) as writer:
        sample.to_excel(
            writer,
            sheet_name="Hoja2",
            index=False,
            startrow=1,
        )

    result = load_data(file_path)

    assert len(result) == 3
    assert result["RH- Carga"].nunique() == 2
    assert "RH- Tiempo Saturacion" in result.columns


def test_load_data_rejects_missing_file(tmp_path):
    file_path = tmp_path / "missing.xlsx"

    with pytest.raises(FileNotFoundError):
        load_data(file_path)


def test_load_data_rejects_missing_columns(tmp_path):
    file_path = tmp_path / "incomplete.xlsx"

    sample = pd.DataFrame({
        "RH- Carga": [101],
    })

    with pd.ExcelWriter(file_path) as writer:
        sample.to_excel(
            writer,
            sheet_name="Hoja2",
            index=False,
            startrow=1,
        )

    with pytest.raises(ValueError, match="Missing required columns"):
        load_data(file_path)


def make_sample_load_data():
    return pd.DataFrame({
        "RH- Carga": [101, 101, 101, 102],
        "Material": ["A", "B", "B", "C"],
        "RH-Tiempo Neto carga": [500, 500, 500, 600],
        "RH- Peso Carga": [3000, 3000, 3000, 1500],
        "RH- Temperatura Saturacion": [1250, 1250, 1250, 0],
        "RH- Tiempo Saturacion": [300, 300, 300, -10],
        "RH- Horno": [1, 1, 1, 2],
        "RH-Familia acero": ["X", "X", "X", "Y"],
        "TDM- Peso de Salida": [1000, 2000, 2000, 1500],
        "RH- Espesor": [1.0, 2.0, 2.0, 3.0],
        "RH- Ancho": [1000, 1200, 1200, 1100],
        "RH- Fecha Produccion": [
        "2025-03-01 10:00:00",
        "2025-03-01 10:00:00",
        "2025-03-01 10:00:00",
        "2025-03-02 11:00:00",
        ],
    })


def test_one_row_per_load():
    result = build_load_dataset(make_sample_load_data())

    assert len(result) == 2
    assert result["carga"].nunique() == 2


def test_duplicate_material_not_counted_twice():
    result = build_load_dataset(make_sample_load_data())
    load = result.loc[result["carga"] == "101"].iloc[0]

    assert load["n_rollos"] == 2
    assert load["peso_rollos_kg"] == 3000
    assert bool(load["peso_consistente"])


def test_weighted_thickness():
    result = build_load_dataset(make_sample_load_data())
    load = result.loc[result["carga"] == "101"].iloc[0]

    expected = (1000 * 1.0 + 2000 * 2.0) / 3000

    assert load["espesor_ponderado_mm"] == pytest.approx(
        expected
    )


def test_invalid_saturation_values_become_missing():
    result = build_load_dataset(make_sample_load_data())
    load = result.loc[result["carga"] == "102"].iloc[0]

    assert pd.isna(load["temp_sat_C"])
    assert pd.isna(load["tiempo_sat_min"])
