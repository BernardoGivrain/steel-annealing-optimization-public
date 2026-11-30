
"""Benchmark reproducible de GA y SA contra MILP."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from src.scheduling_ga import run_scheduling_ga
from src.scheduling_sa import run_scheduling_sa


def _ids(series):
    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"^(\d+)\.0+$", r"\1", regex=True
        )
    )


def _validate_assignment(assignments, loads, options, k):
    """Recalcula la factibilidad y el makespan."""

    required = {"carga", "horno", "duracion_min"}

    if required - set(assignments.columns):
        raise ValueError(
            "Asignacion sin columnas requeridas"
        )

    a = assignments[
        ["carga", "horno", "duracion_min"]
    ].copy()

    a["carga"] = _ids(a["carga"])
    a["horno"] = _ids(a["horno"])

    if (
        a["carga"].duplicated().any()
        or set(a["carga"]) != set(loads["carga"])
    ):
        raise ValueError(
            "La asignacion no conserva todas "
            "las cargas una sola vez"
        )

    selected = set(
        map(
            tuple,
            a[["carga", "horno"]]
            .itertuples(index=False, name=None),
        )
    )

    allowed = set(
        map(
            tuple,
            options[["carga", "horno"]]
            .itertuples(index=False, name=None),
        )
    )

    if not selected.issubset(allowed):
        raise ValueError(
            "Asignacion a horno no candidato"
        )

    joined = a.merge(
        loads,
        on="carga",
        validate="one_to_one",
        suffixes=("", "_original"),
    )

    if not np.allclose(
        joined["duracion_min"],
        joined["duracion_min_original"],
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError(
            "Una duracion fue modificada"
        )

    n_changes = int(
        (
            joined["horno"]
            != joined["horno_actual"]
        ).sum()
    )

    if n_changes > k:
        raise ValueError(
            "Se supero el limite de reasignaciones"
        )

    cmax = float(
        a.groupby("horno")["duracion_min"]
        .sum()
        .max()
    )

    return cmax, n_changes


def run_scheduling_benchmark(
    loads,
    options,
    milp_report,
    output_dir,
    *,
    seeds=range(30),
    max_changes=25,
    ga_parameters=None,
    sa_parameters=None,
):
    """Ejecuta GA y SA con semillas emparejadas."""

    seeds = list(seeds)

    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or any(
            isinstance(s, bool)
            or not isinstance(s, (int, np.integer))
            or s < 0
            for s in seeds
        )
    ):
        raise ValueError(
            "seeds debe contener enteros "
            "no negativos distintos"
        )

    if (
        isinstance(max_changes, bool)
        or not isinstance(
            max_changes, (int, np.integer)
        )
        or max_changes < 0
    ):
        raise ValueError(
            "max_changes debe ser entero no negativo"
        )

    # Preparar la instancia comun.
    l = loads[
        ["carga", "horno_actual", "duracion_min"]
    ].copy()

    o = options[
        [
            "carga",
            "horno",
            "duracion_min",
            "es_horno_actual",
        ]
    ].copy()

    for col in ("carga", "horno_actual"):
        l[col] = _ids(l[col])

    for col in ("carga", "horno"):
        o[col] = _ids(o[col])

    if (
        l.empty
        or o.empty
        or l["carga"].isna().any()
        or o[["carga", "horno"]].isna().any().any()
    ):
        raise ValueError(
            "Instancia vacia o con identificadores nulos"
        )

    if (
        l["carga"].duplicated().any()
        or o.duplicated(["carga", "horno"]).any()
    ):
        raise ValueError(
            "Cargas u opciones duplicadas"
        )

    l["duracion_min"] = pd.to_numeric(
        l["duracion_min"], errors="coerce"
    )

    o["duracion_min"] = pd.to_numeric(
        o["duracion_min"], errors="coerce"
    )

    if (
        not np.isfinite(
            l["duracion_min"].to_numpy()
        ).all()
        or (l["duracion_min"] <= 0).any()
    ):
        raise ValueError(
            "Duraciones invalidas"
        )

    if set(l["carga"]) != set(o["carga"]):
        raise ValueError(
            "Las cargas y opciones no coinciden"
        )

    check = o.merge(
        l,
        on="carga",
        validate="many_to_one",
        suffixes=("_opcion", "_carga"),
    )

    if not np.allclose(
        check["duracion_min_opcion"],
        check["duracion_min_carga"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError(
            "Duraciones inconsistentes entre tablas"
        )

    historical = (
        check["horno"]
        == check["horno_actual"]
    )

    if (
        not check["es_horno_actual"].eq(
            historical
        ).all()
        or not historical.groupby(
            check["carga"]
        ).sum().eq(1).all()
    ):
        raise ValueError(
            "Opciones historicas inconsistentes"
        )

    baseline = float(
        l.groupby("horno_actual")["duracion_min"]
        .sum()
        .max()
    )

    # Referencia MILP con el mismo K.
    milp_assignments = milp_report["assignments"]
    milp_summary = milp_report["summary"].iloc[0]

    if (
        pd.isna(milp_summary["max_changes"])
        or int(
            milp_summary["max_changes"]
        ) != int(max_changes)
    ):
        raise ValueError(
            "La referencia MILP utiliza otro K"
        )

    milp_cmax, milp_changes = _validate_assignment(
        milp_assignments,
        l,
        o,
        int(max_changes),
    )

    if not np.isclose(
        milp_cmax,
        float(milp_summary["cmax_milp_min"]),
        atol=1e-5,
    ):
        raise ValueError(
            "MILP: makespan inconsistente"
        )

    if not np.isclose(
        baseline,
        float(milp_summary["cmax_historico_min"]),
        atol=1e-5,
    ):
        raise ValueError(
            "MILP: instancia historica no coincide"
        )

    # Configuraciones de nuestros algoritmos.
    ga_kwargs = dict(
        population_size=80,
        generations=250,
        crossover_rate=0.85,
        mutation_rate=0.08,
        elite_count=4,
        tournament_size=3,
    )

    sa_kwargs = dict(
        iterations=30000,
        initial_temperature=300.0,
        cooling_rate=0.9997,
    )

    ga_kwargs.update(ga_parameters or {})
    sa_kwargs.update(sa_parameters or {})

    reserved = {
        "seed",
        "max_changes",
        "loads",
        "options",
        "output_dir",
    }

    if (
        reserved & set(ga_kwargs)
        or reserved & set(sa_kwargs)
    ):
        raise ValueError(
            "No se pueden sobrescribir "
            "parametros reservados"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows = []

    # Ejecutar los metodos con cada semilla.
    for seed in seeds:

        algorithms = (
            (
                "GA",
                run_scheduling_ga,
                ga_kwargs,
                "cmax_ga_min",
            ),
            (
                "SA",
                run_scheduling_sa,
                sa_kwargs,
                "cmax_sa_min",
            ),
        )

        for name, runner, kwargs, key in algorithms:

            destination = (
                out
                / "runs"
                / name.lower()
                / f"seed_{seed:03d}"
            )

            started = perf_counter()

            report = runner(
                loads=l,
                options=o,
                output_dir=destination,
                max_changes=int(max_changes),
                seed=int(seed),
                **kwargs,
            )

            elapsed = perf_counter() - started

            cmax, changes = _validate_assignment(
                report["assignments"],
                l,
                o,
                int(max_changes),
            )

            claimed = float(
                report["summary"].iloc[0][key]
            )

            if not np.isclose(
                cmax,
                claimed,
                atol=1e-5,
            ):
                raise ValueError(
                    f"{name}, semilla {seed}: "
                    "makespan inconsistente"
                )

            rows.append({
                "metodo": name,
                "semilla": int(seed),
                "K": int(max_changes),
                "cmax_min": cmax,
                "cmax_h": cmax / 60,
                "reasignaciones": changes,
                "reduccion_simulada_pct": (
                    100 * (baseline - cmax)
                    / baseline
                ),
                "diferencia_vs_milp_pct": (
                    100 * (cmax - milp_cmax)
                    / milp_cmax
                ),
                "tiempo_ejecucion_s": elapsed,
            })

            print(
                f"{name} | semilla={seed} | "
                f"Cmax={cmax / 60:.2f} h | "
                f"cambios={changes} | "
                f"tiempo={elapsed:.2f} s",
                flush=True,
            )

    runs = pd.DataFrame(rows)

    summary = (
        runs.groupby("metodo", as_index=False)
        .agg(
            n_ejecuciones=("semilla", "size"),
            mejor_cmax_min=("cmax_min", "min"),
            mediana_cmax_min=(
                "cmax_min", "median"
            ),
            promedio_cmax_min=(
                "cmax_min", "mean"
            ),
            peor_cmax_min=("cmax_min", "max"),
            desviacion_cmax_min=(
                "cmax_min", "std"
            ),
            promedio_diferencia_vs_milp_pct=(
                "diferencia_vs_milp_pct",
                "mean",
            ),
            tiempo_promedio_s=(
                "tiempo_ejecucion_s", "mean"
            ),
            tiempo_mediano_s=(
                "tiempo_ejecucion_s", "median"
            ),
        )
    )

    summary["referencia_milp_min"] = milp_cmax
    summary["referencia_milp_cambios"] = (
        milp_changes
    )

    summary["milp_optimalidad_demostrada"] = bool(
        milp_summary["optimalidad_demostrada"]
    )

    # Guardar tablas comparativas.
    runs.to_csv(
        out / "benchmark_runs.csv",
        index=False,
    )

    summary.to_csv(
        out / "benchmark_summary.csv",
        index=False,
    )

    return {
        "runs": runs,
        "summary": summary,
        "milp_cmax_min": milp_cmax,
    }
