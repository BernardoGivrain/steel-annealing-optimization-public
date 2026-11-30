
"""Instancias de programación de cargas en hornos paralelos."""

from pathlib import Path

import numpy as np
import pandas as pd


def _ids(values):
    """Normaliza identificadores conservándolos como texto."""
    return (
        values.astype("string")
        .str.strip()
        .str.replace(
            r"^(\d+)\.0+$",
            r"\1",
            regex=True,
        )
    )


def _check_ids(frame, columns, name):
    for col in columns:
        if (
            frame[col].isna().any()
            or frame[col].eq("").any()
        ):
            raise ValueError(
                f"{name}: identificadores inválidos en {col}"
            )


def build_scheduling_problem(
    train,
    candidates,
    output_dir,
    scenario="historical_only",
):
    """
    Construye una instancia simulada de programación.

    Supuestos:
    - Todas las cargas están disponibles en t=0.
    - Cada horno procesa una carga a la vez.
    - No existen interrupciones ni tiempos de cambio.
    - La duración es independiente del horno:
      p_ij = p_i = tiempo_neto_min.

    Los resultados NO son un calendario industrial real.

    scenario:
        historical_only: solo hornos históricos.
        exploratory: históricos + opciones observadas.
    """

    valid_scenarios = {
        "historical_only",
        "exploratory",
    }

    if scenario not in valid_scenarios:
        raise ValueError(
            "scenario debe ser historical_only o exploratory"
        )

    # 1. Validar estructura de entrada.
    expected_train = {
        "carga",
        "tiempo_neto_min",
        "horno",
    }

    expected_candidates = {
        "carga",
        "horno",
        "horno_actual",
        "es_horno_actual",
        "tipo_opcion",
    }

    for name, frame, needed in (
        ("train", train, expected_train),
        ("candidates", candidates, expected_candidates),
    ):
        missing = needed.difference(frame.columns)

        if missing:
            raise ValueError(
                f"{name}: faltan columnas {sorted(missing)}"
            )

    # 2. Preparar copias de trabajo.
    t = train[
        ["carga", "tiempo_neto_min", "horno"]
    ].copy()

    c = candidates[
        [
            "carga",
            "horno",
            "horno_actual",
            "es_horno_actual",
            "tipo_opcion",
        ]
    ].copy()

    t["carga"] = _ids(t["carga"])
    t["horno"] = _ids(t["horno"])

    for column in (
        "carga",
        "horno",
        "horno_actual",
    ):
        c[column] = _ids(c[column])

    _check_ids(
        t,
        ["carga", "horno"],
        "train",
    )

    _check_ids(
        c,
        ["carga", "horno", "horno_actual"],
        "candidates",
    )

    # 3. Comprobar unicidad.
    if t["carga"].duplicated().any():
        raise ValueError(
            "train: cargas duplicadas"
        )

    if c.duplicated(["carga", "horno"]).any():
        raise ValueError(
            "candidates: parejas carga-horno duplicadas"
        )

    if c.empty:
        raise ValueError(
            "candidates está vacío"
        )

    # 4. Validar las duraciones.
    durations = pd.to_numeric(
        t["tiempo_neto_min"],
        errors="coerce",
    )

    if (
        not np.isfinite(
            durations.to_numpy(dtype=float)
        ).all()
        or (durations <= 0).any()
    ):
        raise ValueError(
            "tiempo_neto_min debe ser positivo y finito"
        )

    t["duracion_min"] = durations.astype(float)

    # 5. Validar identificador de horno histórico.
    if (
        c["es_horno_actual"].isna().any()
        or not c["es_horno_actual"]
        .isin([True, False])
        .all()
    ):
        raise ValueError(
            "es_horno_actual debe ser booleano"
        )

    if c["tipo_opcion"].isna().any():
        raise ValueError(
            "tipo_opcion contiene valores nulos"
        )

    joined = c.merge(
        t[
            ["carga", "horno", "duracion_min"]
        ].rename(
            columns={"horno": "horno_train"}
        ),
        on="carga",
        how="left",
        validate="many_to_one",
        indicator=True,
    )

    if joined["_merge"].ne("both").any():
        raise ValueError(
            "Hay cargas candidatas ausentes de train"
        )

    if (
        joined["horno_actual"]
        != joined["horno_train"]
    ).any():
        raise ValueError(
            "El horno histórico difiere de train"
        )

    actual = (
        joined["horno"]
        == joined["horno_actual"]
    )

    if actual.ne(
        joined["es_horno_actual"]
    ).any():
        raise ValueError(
            "es_horno_actual contradice "
            "los identificadores"
        )

    counts = (
        joined.assign(_actual=actual)
        .groupby("carga")["_actual"]
        .sum()
    )

    if not counts.eq(1).all():
        raise ValueError(
            "Cada carga requiere exactamente "
            "una opción histórica"
        )

    # 6. Crear la tabla de cargas.
    loads = (
        joined[
            [
                "carga",
                "duracion_min",
                "horno_actual",
            ]
        ]
        .drop_duplicates("carga")
        .sort_values("carga")
        .reset_index(drop=True)
    )

    # 7. Seleccionar el escenario.
    if scenario == "historical_only":
        joined = joined.loc[actual].copy()

    options = (
        joined[
            [
                "carga",
                "horno",
                "duracion_min",
                "es_horno_actual",
                "tipo_opcion",
            ]
        ]
        .sort_values(["carga", "horno"])
        .reset_index(drop=True)
    )

    # 8. Calcular referencia histórica simulada.
    historical = (
        loads.groupby(
            "horno_actual",
            as_index=False,
        )
        .agg(
            tiempo_asignado_min=(
                "duracion_min",
                "sum",
            ),
            n_cargas=("carga", "size"),
        )
        .rename(
            columns={
                "horno_actual": "horno"
            }
        )
    )

    cmax = float(
        historical["tiempo_asignado_min"].max()
    )

    metrics = pd.DataFrame(
        [
            {
                "scenario": scenario,
                "n_cargas": len(loads),
                "n_hornos_historicos": (
                    historical["horno"].nunique()
                ),
                "n_hornos_candidatos": (
                    options["horno"].nunique()
                ),
                "n_opciones": len(options),
                "cmax_referencia_min": cmax,
                "supuesto": (
                    "todas disponibles t=0; "
                    "p_ij=p_i; sin paradas"
                ),
            }
        ]
    )

    # 9. Exportar los resultados.
    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    loads.to_csv(
        out / "scheduling_loads.csv",
        index=False,
    )

    options.to_csv(
        out / "scheduling_options.csv",
        index=False,
    )

    historical.to_csv(
        out / "historical_workload.csv",
        index=False,
    )

    metrics.to_csv(
        out / "scheduling_assumptions.csv",
        index=False,
    )

    return {
        "loads": loads,
        "options": options,
        "historical_workload": historical,
        "summary": metrics,
    }
