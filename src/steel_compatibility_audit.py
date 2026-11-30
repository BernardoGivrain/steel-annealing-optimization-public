
from itertools import combinations
from pathlib import Path

import pandas as pd


REQUIRED_RAW = [
    "RH- Carga",
    "Material",
    "RH-Acero",
    "RH-Familia acero",
    "RH- Práctica",
    "RH- Horno",
]

ATTRIBUTES = [
    "RH-Acero",
    "RH-Familia acero",
    "RH- Práctica",
    "RH- Horno",
]


def _clean_text(series):
    return (
        series.astype("string")
        .str.strip()
        .replace("", pd.NA)
    )


def audit_steel_compatibility(raw, train, output_dir):
    """
    Audit historical steel combinations.

    Historical co-occurrence does NOT certify
    metallurgical compatibility.
    """

    missing = [
        col for col in REQUIRED_RAW
        if col not in raw.columns
    ]

    if missing:
        raise ValueError(
            f"Columnas faltantes: {missing}"
        )

    if "carga" not in train.columns:
        raise ValueError(
            "Train necesita la columna 'carga'"
        )

    training_ids = _clean_text(train["carga"])

    if (
        training_ids.isna().any()
        or training_ids.duplicated().any()
    ):
        raise ValueError(
            "Identificadores invalidos en train"
        )

    data = raw[REQUIRED_RAW].copy()

    for col in REQUIRED_RAW:
        data[col] = _clean_text(data[col])

    if data[["RH- Carga", "Material"]].isna().any().any():
        raise ValueError(
            "Existen cargas o materiales sin identificador"
        )

    # Analyze training loads only.
    data = data[
        data["RH- Carga"].isin(training_ids)
    ].copy()

    absent = (
        set(training_ids)
        - set(data["RH- Carga"])
    )

    if absent:
        raise ValueError(
            f"No se encontraron {len(absent)} cargas"
        )

    # Identify contradictory duplicated material records.
    counts = (
        data.groupby(
            ["RH- Carga", "Material"],
            dropna=False,
        )[ATTRIBUTES]
        .nunique(dropna=False)
    )

    conflict_keys = counts.index[
        counts.gt(1).any(axis=1)
    ]

    conflicts = pd.DataFrame(
        list(conflict_keys),
        columns=["carga", "material"],
    )

    conflict_loads = set(conflicts["carga"])

    unique_materials = data.drop_duplicates(
        subset=["RH- Carga", "Material"],
        keep="first",
    )

    composition_rows = []
    pair_rows = []

    for load_id, group in unique_materials.groupby(
        "RH- Carga", sort=True
    ):
        codes = sorted(
            group["RH-Acero"]
            .dropna().unique().tolist()
        )

        families = sorted(
            group["RH-Familia acero"]
            .dropna().unique().tolist()
        )

        practices = sorted(
            group["RH- Práctica"]
            .dropna().unique().tolist()
        )

        furnaces = sorted(
            group["RH- Horno"]
            .dropna().unique().tolist()
        )

        missing_attributes = (
            group[ATTRIBUTES].isna().any().any()
        )

        if (
            load_id in conflict_loads
            or missing_attributes
            or len(furnaces) != 1
        ):
            status = "revisar_datos"

        elif len(practices) != 1:
            status = "revisar_practicas"

        elif len(families) > 1:
            status = "revisar_familias"

        elif len(codes) > 1:
            status = "revisar_codigos"

        else:
            status = "un_codigo_registrado"

        composition_rows.append({
            "carga": load_id,
            "n_materiales": len(group),
            "n_codigos_acero": len(codes),
            "n_familias": len(families),
            "n_practicas": len(practices),
            "n_hornos_registrados": len(furnaces),
            "codigos_acero": " | ".join(codes),
            "familias": " | ".join(families),
            "practicas": " | ".join(practices),
            "estado_auditoria": status,
        })

        # Co-occurrence is descriptive, not authorization.
        if status not in (
            "revisar_datos",
            "revisar_practicas",
        ):
            for code_a, code_b in combinations(
                codes, 2
            ):
                pair_rows.append({
                    "carga": load_id,
                    "acero_a": code_a,
                    "acero_b": code_b,
                })

    composition = pd.DataFrame(composition_rows)

    pairs = pd.DataFrame(
        pair_rows,
        columns=["carga", "acero_a", "acero_b"],
    )

    if pairs.empty:
        cooccurrence = pd.DataFrame(
            columns=[
                "acero_a",
                "acero_b",
                "n_cargas_compartidas",
            ]
        )
    else:
        cooccurrence = (
            pairs.groupby(["acero_a", "acero_b"])[
                "carga"
            ]
            .nunique()
            .rename("n_cargas_compartidas")
            .reset_index()
            .sort_values(
                "n_cargas_compartidas",
                ascending=False,
            )
        )

    # Coverage of steel codes across furnaces.
    valid = unique_materials.merge(
        composition[[
            "carga",
            "estado_auditoria",
        ]],
        left_on="RH- Carga",
        right_on="carga",
        how="left",
    )

    valid = valid[
        ~valid["estado_auditoria"].isin([
            "revisar_datos",
            "revisar_practicas",
        ])
    ]

    coverage = (
        valid.dropna(
            subset=["RH-Acero", "RH- Horno"]
        )
        .groupby(["RH-Acero", "RH- Horno"])[
            "RH- Carga"
        ]
        .nunique()
        .rename("n_cargas")
        .reset_index()
        .rename(columns={
            "RH-Acero": "acero",
            "RH- Horno": "horno",
        })
        .sort_values(["acero", "horno"])
    )

    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    reports = {
        "composition_by_load_train.csv": composition,
        "steel_code_cooccurrence_train.csv": cooccurrence,
        "steel_code_furnace_coverage_train.csv": coverage,
        "duplicate_material_conflicts_train.csv": conflicts,
    }

    for filename, frame in reports.items():
        frame.to_csv(
            output_dir / filename,
            index=False,
        )

    return {
        "composition": composition,
        "cooccurrence": cooccurrence,
        "coverage": coverage,
        "conflicts": conflicts,
    }
