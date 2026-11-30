
"""Recocido simulado para la asignacion de cargas a hornos paralelos.

Supuestos:
- Todas las cargas estan disponibles en t=0.
- Una carga ocupa un horno a la vez.
- La duracion no depende del horno: p_ij = p_i.
- Las alternativas son historicamente observadas,
  pero no estan certificadas industrialmente.

Objetivo:
    Minimizar el makespan con un maximo K de reasignaciones.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd


def _ids(series):
    """Normaliza los identificadores de cargas y hornos."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"^(\d+)\.0+$",
            r"\1",
            regex=True,
        )
    )


def run_scheduling_sa(
    loads,
    options,
    output_dir,
    *,
    max_changes=25,
    iterations=30000,
    initial_temperature=300.0,
    cooling_rate=0.9997,
    seed=42,
):
    """Ejecuta SA y exporta sus resultados."""

    # 1. Validar hiperparametros.
    for name, value in {
        "max_changes": max_changes,
        "iterations": iterations,
    }.items():
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
        ):
            raise ValueError(f"{name} debe ser entero")

    if max_changes < 0:
        raise ValueError(
            "max_changes debe ser entero no negativo"
        )

    if iterations < 1:
        raise ValueError(
            "iterations debe ser positivo"
        )

    if (
        not np.isfinite(initial_temperature)
        or initial_temperature <= 0
    ):
        raise ValueError(
            "initial_temperature debe ser positivo y finito"
        )

    if (
        not np.isfinite(cooling_rate)
        or not 0 < cooling_rate < 1
    ):
        raise ValueError(
            "cooling_rate debe estar entre 0 y 1"
        )

    # 2. Comprobar estructura de los datos.
    req_l = {
        "carga",
        "duracion_min",
        "horno_actual",
    }

    req_o = {
        "carga",
        "horno",
        "duracion_min",
        "es_horno_actual",
    }

    if loads.empty or req_l - set(loads.columns):
        raise ValueError(
            "loads: columnas faltantes o datos vacios"
        )

    if options.empty or req_o - set(options.columns):
        raise ValueError(
            "options: columnas faltantes o datos vacios"
        )

    l = loads[list(req_l)].copy()
    o = options[list(req_o)].copy()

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
                "Identificadores invalidos"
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

    # 3. Validar duraciones.
    for frame in (l, o):
        frame["duracion_min"] = pd.to_numeric(
            frame["duracion_min"],
            errors="coerce",
        )

        values = frame[
            "duracion_min"
        ].to_numpy(dtype=float)

        if (
            not np.isfinite(values).all()
            or (values <= 0).any()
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

    joined = o.merge(
        l.rename(
            columns={
                "duracion_min": "duracion_carga"
            }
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

    if (
        not actual.eq(
            joined["es_horno_actual"]
        ).all()
        or not actual.groupby(
            joined["carga"]
        ).sum().eq(1).all()
    ):
        raise ValueError(
            "Cada carga requiere exactamente una "
            "opcion historica consistente"
        )

    # 4. Construir la representacion.
    l = l.sort_values(
        "carga"
    ).reset_index(drop=True)

    furnaces = sorted(
        o["horno"].unique().tolist()
    )

    furnace_index = {
        furnace: index
        for index, furnace in enumerate(furnaces)
    }

    allowed_map = (
        o.groupby("carga")["horno"]
        .agg(list)
        .to_dict()
    )

    allowed = [
        np.array(
            sorted(
                furnace_index[f]
                for f in allowed_map[carga]
            ),
            dtype=int,
        )
        for carga in l["carga"]
    ]

    historical = np.array(
        [
            furnace_index[f]
            for f in l["horno_actual"]
        ],
        dtype=int,
    )

    durations = l[
        "duracion_min"
    ].to_numpy(dtype=float)

    n = len(l)
    kmax = min(int(max_changes), n)

    movable = np.array(
        [
            i for i in range(n)
            if len(allowed[i]) > 1
        ],
        dtype=int,
    )

    rng = np.random.default_rng(seed)
    started = perf_counter()

    # 5. Funcion objetivo.
    def objective(individual):
        work = np.bincount(
            individual,
            weights=durations,
            minlength=len(furnaces),
        )

        cmax = float(work.max())

        changes = int(
            np.count_nonzero(
                individual != historical
            )
        )

        return cmax, changes

    # 6. Inicializacion codiciosa.
    # Se comienza desde la asignacion historica.
    state = historical.copy()

    work = np.bincount(
        state,
        weights=durations,
        minlength=len(furnaces),
    ).astype(float)

    for _ in range(kmax):
        base = float(work.max())
        best_move = None

        for i in movable:
            if state[i] != historical[i]:
                continue

            for furnace in allowed[i]:
                if furnace == state[i]:
                    continue

                trial = work.copy()

                trial[state[i]] -= durations[i]
                trial[furnace] += durations[i]

                candidate_cmax = float(
                    trial.max()
                )

                if (
                    candidate_cmax < base - 1e-9
                    and (
                        best_move is None
                        or candidate_cmax < best_move[0]
                    )
                ):
                    best_move = (
                        candidate_cmax,
                        int(i),
                        int(furnace),
                        trial,
                    )

        if best_move is None:
            break

        _, i, furnace, work = best_move
        state[i] = furnace

    # 7. Guardar mejor solucion inicial.
    score = objective(state)

    best = state.copy()
    best_score = score

    history = [{
        "iteracion": 0,
        "temperatura": initial_temperature,
        "cmax_actual_min": score[0],
        "mejor_cmax_min": best_score[0],
        "reasignaciones_mejor": best_score[1],
    }]

    accepted = 0
    improved = 0

    # 8. Recocido simulado.
    for step in range(1, iterations + 1):

        temperature = (
            initial_temperature
            * cooling_rate ** (step - 1)
        )

        candidate = state.copy()

        if len(movable):
            i = int(
                rng.choice(movable)
            )

            choices = allowed[i][
                allowed[i] != state[i]
            ]

            if len(choices):
                destination = int(
                    rng.choice(choices)
                )

                new_changes = (
                    score[1]
                    - int(
                        state[i] != historical[i]
                    )
                    + int(
                        destination != historical[i]
                    )
                )

                if new_changes <= kmax:
                    candidate[i] = destination

                else:
                    # Si K ya se alcanzo, revertir otra
                    # reasignacion libera una posicion.
                    moved = np.flatnonzero(
                        state != historical
                    )

                    if len(moved):
                        j = int(
                            rng.choice(moved)
                        )

                        candidate[j] = historical[j]
                        candidate[i] = destination

        candidate_score = objective(candidate)

        delta = (
            candidate_score[0] - score[0]
        )

        # Regla de aceptacion de Metropolis.
        if (
            delta <= 0
            or rng.random()
            < np.exp(
                -delta / max(temperature, 1e-300)
            )
        ):
            if (
                candidate_score != score
                or not np.array_equal(
                    candidate, state
                )
            ):
                accepted += 1

            if (
                candidate_score[0]
                < score[0] - 1e-9
            ):
                improved += 1

            state = candidate
            score = candidate_score

        # Conservar la mejor solucion global.
        if score < best_score:
            best = state.copy()
            best_score = score

        history.append({
            "iteracion": step,
            "temperatura": temperature,
            "cmax_actual_min": score[0],
            "mejor_cmax_min": best_score[0],
            "reasignaciones_mejor": best_score[1],
        })

    # 9. Verificar factibilidad final.
    if (
        any(
            int(best[i]) not in allowed[i]
            for i in range(n)
        )
        or best_score[1] > kmax
    ):
        raise AssertionError(
            "Solucion SA no factible"
        )

    # 10. Calcular cargas por horno.
    work_sa = np.bincount(
        best,
        weights=durations,
        minlength=len(furnaces),
    )

    work_historical = np.bincount(
        historical,
        weights=durations,
        minlength=len(furnaces),
    )

    historical_cmax = float(
        work_historical.max()
    )

    # 11. Construir resultados.
    assignments = pd.DataFrame({
        "carga": l["carga"],
        "horno": [
            furnaces[j]
            for j in best
        ],
        "duracion_min": durations,
        "es_horno_actual": (
            best == historical
        ),
        "metodo": "sa",
    })

    workloads = pd.DataFrame({
        "horno": furnaces,
        "historical_min": work_historical,
        "sa_min": work_sa,
    })

    summary = pd.DataFrame([{
        "metodo": "sa",
        "semilla": seed,
        "n_cargas": n,
        "n_hornos": len(furnaces),
        "n_opciones": len(o),
        "max_changes": int(max_changes),
        "n_reasignaciones": best_score[1],
        "cmax_historico_min": historical_cmax,
        "cmax_sa_min": best_score[0],
        "reduccion_simulada_pct": (
            100
            * (historical_cmax - best_score[0])
            / historical_cmax
        ),
        "iteraciones": iterations,
        "temperatura_inicial": initial_temperature,
        "tasa_enfriamiento": cooling_rate,
        "movimientos_aceptados": accepted,
        "movimientos_mejora": improved,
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

    # 12. Exportar archivos.
    out = Path(output_dir)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    assignments.to_csv(
        out / "sa_assignments.csv",
        index=False,
    )

    workloads.to_csv(
        out / "sa_workloads.csv",
        index=False,
    )

    summary.to_csv(
        out / "sa_summary.csv",
        index=False,
    )

    convergence.to_csv(
        out / "sa_convergence.csv",
        index=False,
    )

    return {
        "assignments": assignments,
        "workloads": workloads,
        "summary": summary,
        "convergence": convergence,
    }
