
"""Heurísticas de asignación para hornos paralelos."""

from pathlib import Path

import numpy as np
import pandas as pd


def _ids(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    )


def run_scheduling_baselines(loads, options, output_dir):
    """
    Compara asignación histórica y heurística LPT.

    Supuestos:
    - Todas las cargas están disponibles en t=0.
    - Cada horno procesa una carga a la vez.
    - La duración es independiente del horno.
    - No se modelan paradas ni cambios de programa.

    NO representa una optimización industrial validada.
    """

    required_loads = {
        "carga", "duracion_min", "horno_actual"
    }
    required_options = {
        "carga", "horno", "duracion_min",
        "es_horno_actual"
    }

    for name, frame, required in (
        ("loads", loads, required_loads),
        ("options", options, required_options),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name}: faltan columnas {sorted(missing)}"
            )

    l = loads[list(sorted(required_loads))].copy()
    o = options[list(sorted(required_options))].copy()

    for column in ("carga", "horno_actual"):
        l[column] = _ids(l[column])

    for column in ("carga", "horno"):
        o[column] = _ids(o[column])

    for name, frame, columns in (
        ("loads", l, ("carga", "horno_actual")),
        ("options", o, ("carga", "horno")),
    ):
        if (
            frame.empty
            or frame[list(columns)].isna().any().any()
            or frame[list(columns)].eq("").any().any()
        ):
            raise ValueError(
                f"{name}: identificadores inválidos "
                "o datos vacíos"
            )

    if (
        l["carga"].duplicated().any()
        or o.duplicated(["carga", "horno"]).any()
    ):
        raise ValueError(
            "Cargas u opciones duplicadas"
        )

    if set(l["carga"]) != set(o["carga"]):
        raise ValueError(
            "Las cargas de loads y options no coinciden"
        )

    # Validar duraciones positivas y finitas.
    l["duracion_min"] = pd.to_numeric(
        l["duracion_min"], errors="coerce"
    )
    o["duracion_min"] = pd.to_numeric(
        o["duracion_min"], errors="coerce"
    )

    for frame in (l, o):
        durations = frame["duracion_min"]

        if (
            not np.isfinite(
                durations.to_numpy(dtype=float)
            ).all()
            or (durations <= 0).any()
        ):
            raise ValueError(
                "Duraciones inválidas"
            )

    joined = o.merge(
        l,
        on="carga",
        how="left",
        suffixes=("_opcion", "_carga"),
        validate="many_to_one",
    )

    if not np.allclose(
        joined["duracion_min_opcion"],
        joined["duracion_min_carga"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError(
            "Duraciones distintas entre cargas "
            "y opciones"
        )

    # Verificar la referencia histórica.
    actual = (
        joined["horno"] == joined["horno_actual"]
    )

    if (
        joined["es_horno_actual"].isna().any()
        or not joined["es_horno_actual"]
        .isin([True, False]).all()
        or not (
            joined["es_horno_actual"] == actual
        ).all()
    ):
        raise ValueError(
            "Indicadores de horno histórico inválidos"
        )

    counts = (
        joined.groupby("carga")[
            "es_horno_actual"
        ].sum()
    )

    if not counts.eq(1).all():
        raise ValueError(
            "Cada carga necesita exactamente "
            "un horno histórico"
        )

    # Preparar estructuras.
    furnaces = sorted(set(o["horno"]))

    allowed = (
        o.groupby("carga")["horno"]
        .agg(list)
        .to_dict()
    )

    duration = (
        l.set_index("carga")["duracion_min"]
        .to_dict()
    )

    current = (
        l.set_index("carga")["horno_actual"]
        .to_dict()
    )

    # Construir la asignación histórica.
    historical_rows = [
        (c, current[c], duration[c])
        for c in sorted(duration)
    ]

    def measure(rows, method):
        assignments = pd.DataFrame(
            rows,
            columns=[
                "carga", "horno", "duracion_min"
            ],
        )

        assignments["metodo"] = method

        workload = (
            assignments.groupby("horno")[
                "duracion_min"
            ]
            .sum()
            .reindex(furnaces, fill_value=0.0)
        )

        return (
            assignments,
            workload,
            float(workload.max()),
        )

    historical, hist_work, hist_cmax = measure(
        historical_rows, "historical"
    )

    # Heurística LPT restringida a hornos candidatos.
    workload = {
        j: 0.0 for j in furnaces
    }

    greedy_rows = []

    ordered_loads = sorted(
        duration,
        key=lambda c: (-duration[c], c),
    )

    for c in ordered_loads:
        furnace = min(
            allowed[c],
            key=lambda j: (
                workload[j],
                j,
            ),
        )

        greedy_rows.append(
            (c, furnace, duration[c])
        )

        workload[furnace] += duration[c]

    heuristic, lpt_work, lpt_cmax = measure(
        greedy_rows, "lpt"
    )

    assignments = pd.concat(
        [historical, heuristic],
        ignore_index=True,
    )

    workloads = pd.DataFrame({
        "horno": furnaces,
        "historical_min": hist_work.to_numpy(),
        "lpt_min": lpt_work.to_numpy(),
    })

    total = float(
        l["duracion_min"].sum()
    )

    summary = pd.DataFrame([{
        "n_cargas": len(l),
        "n_hornos": len(furnaces),
        "n_opciones": len(o),
        "trabajo_total_min": total,
        "cmax_historico_min": hist_cmax,
        "cmax_lpt_min": lpt_cmax,
        "reduccion_simulada_pct": (
            100 * (hist_cmax - lpt_cmax)
            / hist_cmax
        ),
        "cota_inferior_simple_min": max(
            total / len(furnaces),
            float(l["duracion_min"].max()),
        ),
        "escenario": (
            "simulado: t=0, p_ij=p_i, "
            "sin capacidad ni disponibilidad "
            "verificadas"
        ),
    }])

    # Exportar resultados.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    assignments.to_csv(
        output_dir / "baseline_assignments.csv",
        index=False,
    )

    workloads.to_csv(
        output_dir / "baseline_workloads.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "baseline_comparison.csv",
        index=False,
    )

    return {
        "assignments": assignments,
        "workloads": workloads,
        "summary": summary,
    }
