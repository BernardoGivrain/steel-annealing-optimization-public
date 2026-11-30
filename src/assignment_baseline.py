
from pathlib import Path

import pandas as pd

def _normalize_id(series):
    """Normaliza identificadores, conservándolos como texto."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    )

def build_assignment_baseline(
    options,
    summary,
    output_dir,
):
    """
    Incorpora todas las asignaciones históricas y
    conserva alternativas con evidencia observada.

    NO certifica compatibilidad metalúrgica,
    capacidad ni disponibilidad de los hornos.
    """

    required_options = {
        "carga", "codigos_acero",
        "horno_actual", "horno", "n_cargas"
    }
    required_summary = {
        "carga", "codigos_acero", "horno_actual"
    }

    for name, frame, required in (
        ("options", options, required_options),
        ("summary", summary, required_summary),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"Faltan columnas en {name}: "
                f"{sorted(missing)}"
            )

    base = summary[
        ["carga", "codigos_acero", "horno_actual"]
    ].copy()

    observed = options[
        [
            "carga", "codigos_acero",
            "horno_actual", "horno", "n_cargas"
        ]
    ].copy()

    for frame in (base, observed):
        for column in (
            "carga", "codigos_acero", "horno_actual"
        ):
            frame[column] = _normalize_id(frame[column])

    observed["horno"] = _normalize_id(
        observed["horno"]
    )

    # Validar identificadores.
    for name, frame, columns in (
        (
            "summary", base,
            ["carga", "codigos_acero", "horno_actual"]
        ),
        (
            "options", observed,
            [
                "carga", "codigos_acero",
                "horno_actual", "horno"
            ]
        ),
    ):
        if (
            frame[columns].isna().any().any()
            or frame[columns].eq("").any().any()
        ):
            raise ValueError(
                f"Identificadores inválidos en {name}"
            )

    if base["carga"].duplicated().any():
        raise ValueError(
            "Existen cargas duplicadas en summary"
        )

    if observed.duplicated(
        ["carga", "horno"]
    ).any():
        raise ValueError(
            "Existen opciones carga-horno duplicadas"
        )

    # Comprobar concordancia entre ambos archivos.
    validation = observed.merge(
        base,
        on="carga",
        how="left",
        validate="many_to_one",
        suffixes=("_op", "_base"),
    )

    if validation["horno_actual_base"].isna().any():
        raise ValueError(
            "Hay opciones de cargas no incluidas "
            "en el resumen"
        )

    for column in ("codigos_acero", "horno_actual"):
        if (
            validation[f"{column}_op"]
            != validation[f"{column}_base"]
        ).any():
            raise ValueError(
                f"Inconsistencia en {column}"
            )

    observed["n_cargas"] = pd.to_numeric(
        observed["n_cargas"],
        errors="coerce",
    ).astype("Float64")

    if (
        observed["n_cargas"].isna().any()
        or observed["n_cargas"].lt(1).any()
    ):
        raise ValueError(
            "La cobertura contiene conteos inválidos"
        )

    # Clasificar opciones con soporte.
    observed["tipo_opcion"] = (
        "alternativa_observada"
    )

    is_current = (
        observed["horno"] == observed["horno_actual"]
    )

    observed.loc[
        is_current, "tipo_opcion"
    ] = "historica_con_soporte"

    # Recuperar los hornos históricos excluidos.
    historical = base.rename(
        columns={"horno_actual": "horno"}
    ).copy()

    historical["horno_actual"] = historical["horno"]
    historical["n_cargas"] = pd.Series(
        pd.NA,
        index=historical.index,
        dtype="Float64",
    )
    historical["tipo_opcion"] = (
        "historica_sin_umbral"
    )

    existing_pairs = set(
        zip(observed["carga"], observed["horno"])
    )

    missing_historical = [
        (load, furnace) not in existing_pairs
        for load, furnace in zip(
            historical["carga"],
            historical["horno"],
        )
    ]

    historical = historical.loc[
        missing_historical
    ].copy()

    # Construir matriz de candidatos.
    candidates = pd.concat(
        [observed, historical],
        ignore_index=True,
    )

    candidates["es_horno_actual"] = (
        candidates["horno"]
        == candidates["horno_actual"]
    )

    candidates = candidates.sort_values(
        ["carga", "es_horno_actual", "horno"],
        ascending=[True, False, True],
    ).reset_index(drop=True)

    # Comprobar invariantes.
    if candidates.duplicated(
        ["carga", "horno"]
    ).any():
        raise AssertionError(
            "Se generaron opciones duplicadas"
        )

    historical_counts = (
        candidates.groupby("carga")[
            "es_horno_actual"
        ].sum()
    )

    if not historical_counts.eq(1).all():
        raise AssertionError(
            "Cada carga debe tener exactamente "
            "un horno histórico"
        )

    counts = (
        candidates.groupby(
            "carga", as_index=False
        )
        .agg(
            n_opciones=("horno", "size"),
            n_alternativas=(
                "es_horno_actual",
                lambda x: int((~x).sum()),
            ),
        )
    )

    audit = base.merge(
        counts,
        on="carga",
        validate="one_to_one",
    )

    audit["tiene_alternativas"] = (
        audit["n_alternativas"] > 0
    )

    # Exportación.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    candidates.to_csv(
        output_dir / "assignment_candidates.csv",
        index=False,
    )

    audit.to_csv(
        output_dir / "assignment_baseline_summary.csv",
        index=False,
    )

    return {
        "candidates": candidates,
        "summary": audit,
    }