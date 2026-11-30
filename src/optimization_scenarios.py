
from pathlib import Path

import pandas as pd


def _clean_horno(series):
    """Normaliza identificadores como 1, '1' y '1.0'."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    )


def build_observed_furnace_options(
    train,
    composition,
    coverage,
    output_dir,
    min_support=10,
):
    """
    Construye opciones de horno con respaldo histórico.

    IMPORTANTE:
    Estas opciones NO representan autorizaciones
    industriales ni compatibilidad certificada.
    """

    if min_support < 1:
        raise ValueError("min_support debe ser >= 1")

    # 1. Validar columnas de entrada.
    required_composition = {
        "carga",
        "n_codigos_acero",
        "n_familias",
        "n_practicas",
        "n_hornos_registrados",
        "estado_auditoria",
        "codigos_acero",
    }
    required_train = {"carga", "horno"}
    required_coverage = {"acero", "horno", "n_cargas"}

    for name, frame, required in (
        ("composition", composition, required_composition),
        ("train", train, required_train),
        ("coverage", coverage, required_coverage),
    ):
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"Faltan columnas en {name}: {sorted(missing)}"
            )

    # 2. Seleccionar cargas de un solo código.
    c = composition.copy()

    c["carga"] = (
        c["carga"].astype("string").str.strip()
    )
    c["codigos_acero"] = (
        c["codigos_acero"].astype("string").str.strip()
    )

    for column in (
        "n_codigos_acero",
        "n_familias",
        "n_practicas",
        "n_hornos_registrados",
    ):
        c[column] = pd.to_numeric(
            c[column], errors="coerce"
        )

    selected = c.loc[
        c["n_codigos_acero"].eq(1)
        & c["n_familias"].eq(1)
        & c["n_practicas"].eq(1)
        & c["n_hornos_registrados"].eq(1)
        & c["estado_auditoria"].eq(
            "un_codigo_registrado"
        ),
        ["carga", "codigos_acero"],
    ].copy()

    if selected["carga"].duplicated().any():
        raise ValueError(
            "Hay cargas duplicadas en composition"
        )

    # 3. Recuperar el horno histórico.
    historical = train[["carga", "horno"]].copy()

    historical["carga"] = (
        historical["carga"].astype("string").str.strip()
    )
    historical["horno"] = _clean_horno(
        historical["horno"]
    )

    if historical["carga"].duplicated().any():
        raise ValueError(
            "Hay cargas duplicadas en train"
        )

    selected = selected.merge(
        historical.rename(
            columns={"horno": "horno_actual"}
        ),
        on="carga",
        how="left",
        validate="one_to_one",
    )

    if selected["horno_actual"].isna().any():
        raise ValueError(
            "Falta el horno histórico para alguna carga"
        )

    # 4. Preparar la cobertura histórica.
    support = coverage[
        ["acero", "horno", "n_cargas"]
    ].copy()

    support["acero"] = (
        support["acero"].astype("string").str.strip()
    )
    support["horno"] = _clean_horno(
        support["horno"]
    )
    support["n_cargas"] = pd.to_numeric(
        support["n_cargas"], errors="coerce"
    )

    # Cada pareja acero-horno debe ser única.
    repeated = support.duplicated(
        ["acero", "horno"],
        keep=False,
    )

    if repeated.any():
        examples = support.loc[
            repeated, ["acero", "horno"]
        ].head(10)

        raise ValueError(
            "Hay pares acero-horno duplicados:\n"
            + examples.to_string(index=False)
        )

    # Aplicar el mínimo de evidencia histórica.
    support = support.loc[
        support["n_cargas"] >= min_support
    ].copy()

    # 5. Construir alternativas observadas.
    # Un acero puede aparecer en muchos hornos.
    options = selected.merge(
        support,
        left_on="codigos_acero",
        right_on="acero",
        how="inner",
        validate="many_to_many",
    )

    # No permitir alternativas repetidas.
    if options.duplicated(
        ["carga", "horno"]
    ).any():
        raise ValueError(
            "La unión produjo opciones duplicadas"
        )

    options["es_horno_actual"] = (
        options["horno"] == options["horno_actual"]
    )

    options["estado"] = (
        "alternativa_con_evidencia_historica"
    )

    options = options[
        [
            "carga",
            "codigos_acero",
            "horno_actual",
            "horno",
            "n_cargas",
            "es_horno_actual",
            "estado",
        ]
    ].sort_values(
        ["carga", "horno"]
    ).reset_index(drop=True)

    # 6. Resumir alternativas por carga.
    counts = (
        options.assign(
            es_alternativo=~options["es_horno_actual"]
        )
        .groupby("carga", as_index=False)
        .agg(
            n_hornos_observados=(
                "horno", "nunique"
            ),
            n_hornos_alternativos=(
                "es_alternativo", "sum"
            ),
        )
    )

    summary = selected.merge(
        counts,
        on="carga",
        how="left",
        validate="one_to_one",
    )

    for column in (
        "n_hornos_observados",
        "n_hornos_alternativos",
    ):
        summary[column] = (
            summary[column].fillna(0).astype(int)
        )

    summary["tiene_alternativas"] = (
        summary["n_hornos_alternativos"] > 0
    )

    summary = summary.sort_values(
        "carga"
    ).reset_index(drop=True)

    # 7. Guardar resultados.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    options.to_csv(
        output_dir / "observed_furnace_options.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "observed_furnace_summary.csv",
        index=False,
    )

    return {
        "options": options,
        "summary": summary,
    }
