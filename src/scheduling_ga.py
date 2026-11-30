
"""Algoritmo genetico para asignacion simulada de cargas.

Objetivo: minimizar makespan con un maximo K de cambios.

Supuestos:
- Las cargas estan disponibles desde t=0.
- Un horno procesa una carga a la vez.
- La duracion no depende del horno: p_ij = p_i.
- Los hornos candidatos son alternativas observadas,
  no necesariamente opciones industriales certificadas.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


def _ids(series):
    """Normaliza identificadores como texto."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"^(\d+)\.0+$", r"\1", regex=True
        )
    )


def run_scheduling_ga(
    loads,
    options,
    output_dir,
    *,
    max_changes=25,
    population_size=80,
    generations=250,
    crossover_rate=0.85,
    mutation_rate=0.08,
    elite_count=4,
    tournament_size=3,
    seed=42,
):
    """Ejecuta el algoritmo genetico y exporta resultados."""

    # 1. Validar hiperparametros.
    integer_params = {
        "max_changes": max_changes,
        "population_size": population_size,
        "generations": generations,
        "elite_count": elite_count,
        "tournament_size": tournament_size,
    }

    for name, value in integer_params.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
        ):
            raise ValueError(f"{name} debe ser entero")

    if (
        max_changes < 0
        or population_size < 4
        or generations < 1
    ):
        raise ValueError(
            "max_changes >= 0, population_size >= 4 "
            "y generations >= 1"
        )

    if not (
        1 <= elite_count < population_size
    ):
        raise ValueError("elite_count fuera de rango")

    if not (
        2 <= tournament_size <= population_size
    ):
        raise ValueError("tournament_size fuera de rango")

    if not (
        0 <= crossover_rate <= 1
        and 0 <= mutation_rate <= 1
    ):
        raise ValueError(
            "Las probabilidades deben estar entre 0 y 1"
        )

    # 2. Validar entradas.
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

        if missing or frame.empty:
            raise ValueError(
                f"{name}: columnas faltantes "
                f"{sorted(missing)} o datos vacios"
            )

    l = loads[
        ["carga", "duracion_min", "horno_actual"]
    ].copy()

    o = options[
        [
            "carga", "horno", "duracion_min",
            "es_horno_actual"
        ]
    ].copy()

    for col in ("carga", "horno_actual"):
        l[col] = _ids(l[col])

    for col in ("carga", "horno"):
        o[col] = _ids(o[col])

    for frame, columns in (
        (l, ["carga", "horno_actual"]),
        (o, ["carga", "horno"]),
    ):
        if (
            frame[columns].isna().any().any()
            or frame[columns].eq("").any().any()
        ):
            raise ValueError(
                "Identificadores vacios o nulos"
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
            "Los identificadores de cargas no coinciden"
        )

    # 3. Comprobar tiempos y hornos historicos.
    l["duracion_min"] = pd.to_numeric(
        l["duracion_min"], errors="coerce"
    )

    o["duracion_min"] = pd.to_numeric(
        o["duracion_min"], errors="coerce"
    )

    for frame in (l, o):
        durations = frame["duracion_min"].to_numpy(
            dtype=float
        )

        if (
            not np.isfinite(durations).all()
            or (durations <= 0).any()
        ):
            raise ValueError(
                "Duraciones deben ser positivas y finitas"
            )

    if (
        o["es_horno_actual"].isna().any()
        or not o["es_horno_actual"]
        .isin([True, False]).all()
    ):
        raise ValueError(
            "es_horno_actual debe ser booleano"
        )

    l = l.sort_values(
        "carga"
    ).reset_index(drop=True)

    joined = o.merge(
        l.rename(
            columns={"duracion_min": "duracion_carga"}
        ),
        on="carga",
        validate="many_to_one",
    )

    if not np.allclose(
        joined["duracion_min"],
        joined["duracion_carga"],
        atol=1e-7,
        rtol=0,
    ):
        raise ValueError(
            "Duraciones distintas entre cargas y opciones"
        )

    actual = (
        joined["horno"] == joined["horno_actual"]
    )

    if not actual.eq(
        joined["es_horno_actual"]
    ).all():
        raise ValueError(
            "Indicadores de horno historico inconsistentes"
        )

    if not actual.groupby(
        joined["carga"]
    ).sum().eq(1).all():
        raise ValueError(
            "Cada carga requiere exactamente "
            "una opcion historica"
        )

    # 4. Construir la representacion genetica.
    furnaces = sorted(
        o["horno"].unique().tolist()
    )

    furnace_index = {
        furnace: idx
        for idx, furnace in enumerate(furnaces)
    }

    allowed_raw = (
        o.groupby("carga")["horno"]
        .agg(list)
        .to_dict()
    )

    allowed = [
        np.array(
            sorted(
                furnace_index[j]
                for j in allowed_raw[carga]
            ),
            dtype=int,
        )
        for carga in l["carga"]
    ]

    current = np.array(
        [
            furnace_index[j]
            for j in l["horno_actual"]
        ],
        dtype=int,
    )

    durations = l["duracion_min"].to_numpy(
        dtype=float
    )

    n = len(l)
    kmax = min(int(max_changes), n)

    rng = np.random.default_rng(seed)
    started = perf_counter()

    # 5. Reparar soluciones que excedan K.
    def repair(individual):
        individual = individual.copy()

        changed = np.flatnonzero(
            individual != current
        )

        if len(changed) > kmax:
            revert = rng.choice(
                changed,
                size=len(changed) - kmax,
                replace=False,
            )

            individual[revert] = current[revert]

        return individual

    # 6. Calcular funcion objetivo.
    def score(individual):
        work = np.bincount(
            individual,
            weights=durations,
            minlength=len(furnaces),
        )

        cmax = float(work.max())

        n_changes = int(
            np.count_nonzero(
                individual != current
            )
        )

        # Cmax es el objetivo principal.
        # Cambios es criterio secundario de desempate.
        return cmax, n_changes

    # 7. Generar individuo aleatorio factible.
    def random_individual():
        individual = current.copy()

        movable = [
            i for i in range(n)
            if len(allowed[i]) > 1
        ]

        if movable and kmax:
            count = int(
                rng.integers(
                    0,
                    min(kmax, len(movable)) + 1,
                )
            )

            if count:
                positions = rng.choice(
                    movable,
                    size=count,
                    replace=False,
                )

                for i in positions:
                    alternatives = allowed[i][
                        allowed[i] != current[i]
                    ]

                    individual[i] = int(
                        rng.choice(alternatives)
                    )

        return individual

    # 8. Construir individuo inicial codicioso.
    def greedy_individual():
        individual = current.copy()

        work = np.bincount(
            individual,
            weights=durations,
            minlength=len(furnaces),
        ).astype(float)

        for _ in range(kmax):
            best = None
            base = float(work.max())

            for i in range(n):
                if individual[i] != current[i]:
                    continue

                old_furnace = individual[i]

                for new_furnace in allowed[i]:
                    if new_furnace == old_furnace:
                        continue

                    trial = work.copy()

                    trial[old_furnace] -= durations[i]
                    trial[new_furnace] += durations[i]

                    candidate = float(trial.max())

                    if (
                        candidate < base - 1e-9
                        and (
                            best is None
                            or candidate < best[0]
                        )
                    ):
                        best = (
                            candidate,
                            i,
                            int(new_furnace),
                            trial,
                        )

            if best is None:
                break

            _, i, new_furnace, work = best
            individual[i] = new_furnace

        return individual

    # 9. Crear poblacion inicial.
    population = [
        current.copy(),
        greedy_individual(),
    ]

    population.extend(
        random_individual()
        for _ in range(
            population_size - len(population)
        )
    )

    history = []

    global_best = None
    global_score = (
        float("inf"),
        float("inf"),
    )

    # 10. Evolucion generacional.
    for generation in range(generations + 1):

        scores = [
            score(individual)
            for individual in population
        ]

        ranking = sorted(
            range(len(population)),
            key=lambda i: scores[i],
        )

        best_index = ranking[0]

        # Conservar la mejor solucion global.
        if scores[best_index] < global_score:
            global_score = scores[best_index]

            global_best = (
                population[best_index].copy()
            )

        history.append({
            "generacion": generation,
            "mejor_cmax_min": global_score[0],
            "reasignaciones_mejor": global_score[1],
            "mejor_generacion_min": (
                scores[best_index][0]
            ),
            "promedio_cmax_min": float(
                np.mean(
                    [s[0] for s in scores]
                )
            ),
        })

        if generation == generations:
            break

        # Seleccion por torneo.
        def select_parent():
            picks = rng.choice(
                len(population),
                size=tournament_size,
                replace=False,
            )

            chosen = min(
                picks,
                key=lambda i: scores[i],
            )

            return population[chosen]

        # Elitismo.
        next_population = [
            population[i].copy()
            for i in ranking[:elite_count]
        ]

        while len(next_population) < population_size:

            parent_a = select_parent()
            parent_b = select_parent()

            # Cruzamiento uniforme.
            if rng.random() < crossover_rate:
                mask = rng.random(n) < 0.5

                child = np.where(
                    mask,
                    parent_a,
                    parent_b,
                ).astype(int)
            else:
                child = parent_a.copy()

            # Mutacion restringida a hornos candidatos.
            positions = np.flatnonzero(
                rng.random(n) < mutation_rate
            )

            for i in positions:
                alternatives = allowed[i][
                    allowed[i] != child[i]
                ]

                if len(alternatives):
                    child[i] = int(
                        rng.choice(alternatives)
                    )

            next_population.append(
                repair(child)
            )

        population = next_population

    # 11. Construir tablas finales.
    assignments = pd.DataFrame({
        "carga": l["carga"],
        "horno": [
            furnaces[j]
            for j in global_best
        ],
        "duracion_min": durations,
        "es_horno_actual": (
            global_best == current
        ),
        "metodo": "ga",
    })

    n_changes = int(
        np.count_nonzero(
            global_best != current
        )
    )

    work = np.bincount(
        global_best,
        weights=durations,
        minlength=len(furnaces),
    )

    historical_work = np.bincount(
        current,
        weights=durations,
        minlength=len(furnaces),
    )

    workloads = pd.DataFrame({
        "horno": furnaces,
        "historical_min": historical_work,
        "ga_min": work,
    })

    cmax = float(work.max())
    historical_cmax = float(
        historical_work.max()
    )

    summary = pd.DataFrame([{
        "metodo": "ga",
        "semilla": seed,
        "n_cargas": n,
        "n_hornos": len(furnaces),
        "n_opciones": len(o),
        "max_changes": int(max_changes),
        "n_reasignaciones": n_changes,
        "cmax_historico_min": historical_cmax,
        "cmax_ga_min": cmax,
        "reduccion_simulada_pct": (
            100
            * (historical_cmax - cmax)
            / historical_cmax
        ),
        "generaciones": generations,
        "poblacion": population_size,
        "tiempo_ejecucion_s": (
            perf_counter() - started
        ),
        "optimalidad_certificada": False,
        "modelo": (
            "simulado: t=0; p_ij=p_i; "
            "alternativas observadas"
        ),
    }])

    convergence = pd.DataFrame(history)

    # 12. Exportar resultados.
    out = Path(output_dir)

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    assignments.to_csv(
        out / "ga_assignments.csv",
        index=False,
    )

    workloads.to_csv(
        out / "ga_workloads.csv",
        index=False,
    )

    summary.to_csv(
        out / "ga_summary.csv",
        index=False,
    )

    convergence.to_csv(
        out / "ga_convergence.csv",
        index=False,
    )

    return {
        "assignments": assignments,
        "workloads": workloads,
        "summary": summary,
        "convergence": convergence,
    }
    