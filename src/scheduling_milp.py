
"""MILP para asignar cargas a hornos paralelos.

Escenario computacional simplificado; no es un
calendario industrial validado.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix


def _ids(series):
    """Normaliza identificadores como texto."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(
            r"^(\d+)\.0+$",
            r"\1",
            regex=True,
        )
    )


def run_scheduling_milp(
    loads,
    options,
    output_dir,
    *,
    max_changes=None,
    time_limit=120.0,
    mip_rel_gap=0.001,
):
    """
    Minimiza Cmax con duraciones fijas por carga.

    Supuestos:
    - Todas las cargas están disponibles en t=0.
    - Cada horno procesa una carga a la vez.
    - p_ij = p_i: duración independiente del horno.
    - Sin interrupciones ni tiempos de cambio.
    - Hornos candidatos no necesariamente certificados.

    max_changes:
        None: reasignaciones sin límite.
        0: conservar asignaciones históricas.
        K: permitir como máximo K reasignaciones.

    time_limit:
        Tiempo máximo de solución, en segundos.

    mip_rel_gap:
        Tolerancia relativa de optimalidad del solver.
    """

    needed_l = {
        "carga",
        "duracion_min",
        "horno_actual",
    }

    needed_o = {
        "carga",
        "horno",
        "duracion_min",
        "es_horno_actual",
    }

    # 1. Validación de columnas.
    for name, frame, required in (
        ("loads", loads, needed_l),
        ("options", options, needed_o),
    ):
        missing = required - set(frame.columns)

        if missing:
            raise ValueError(
                f"{name}: faltan columnas {sorted(missing)}"
            )

    if (
        not isinstance(time_limit, (int, float))
        or not np.isfinite(time_limit)
        or time_limit <= 0
    ):
        raise ValueError(
            "time_limit debe ser positivo y finito"
        )

    if (
        not isinstance(mip_rel_gap, (int, float))
        or not np.isfinite(mip_rel_gap)
        or not 0 <= mip_rel_gap < 1
    ):
        raise ValueError(
            "mip_rel_gap debe estar entre 0 y 1 (exclusivo)"
        )

    if max_changes is not None:
        if (
            isinstance(max_changes, bool)
            or not isinstance(
                max_changes, (int, np.integer)
            )
            or max_changes < 0
        ):
            raise ValueError(
                "max_changes debe ser entero no "
                "negativo o None"
            )

    # 2. Preparar datos.
    l = loads[
        ["carga", "duracion_min", "horno_actual"]
    ].copy()

    o = options[
        [
            "carga",
            "horno",
            "duracion_min",
            "es_horno_actual",
        ]
    ].copy()

    for column in ("carga", "horno_actual"):
        l[column] = _ids(l[column])

    for column in ("carga", "horno"):
        o[column] = _ids(o[column])

    for name, frame, columns in (
        ("loads", l, ["carga", "horno_actual"]),
        ("options", o, ["carga", "horno"]),
    ):
        if (
            frame.empty
            or frame[columns].isna().any().any()
            or frame[columns].eq("").any().any()
        ):
            raise ValueError(
                f"{name}: identificadores inválidos "
                "o dataframe vacío"
            )

    if (
        l["carga"].duplicated().any()
        or o.duplicated(["carga", "horno"]).any()
    ):
        raise ValueError(
            "Cargas u opciones duplicadas"
        )

    if set(o["carga"]) != set(l["carga"]):
        raise ValueError(
            "Las cargas de loads y options no coinciden"
        )

    # 3. Validar duraciones.
    for frame in (l, o):
        frame["duracion_min"] = pd.to_numeric(
            frame["duracion_min"],
            errors="coerce",
        )

        values = frame["duracion_min"].to_numpy(
            dtype=float
        )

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

    # 4. Verificar correspondencia con las cargas.
    merged = o.merge(
        l.rename(
            columns={
                "duracion_min": "duracion_carga"
            }
        ),
        on="carga",
        how="left",
        validate="many_to_one",
    )

    if merged["horno_actual"].isna().any():
        raise ValueError(
            "Faltan cargas de options en loads"
        )

    if not np.allclose(
        merged["duracion_min"],
        merged["duracion_carga"],
        rtol=0,
        atol=1e-7,
    ):
        raise ValueError(
            "Duraciones distintas entre opciones y cargas"
        )

    real_actual = (
        merged["horno"] == merged["horno_actual"]
    )

    if not real_actual.eq(
        merged["es_horno_actual"]
    ).all():
        raise ValueError(
            "es_horno_actual inconsistente"
        )

    counts = real_actual.groupby(
        merged["carga"]
    ).sum()

    if not counts.eq(1).all():
        raise ValueError(
            "Cada carga requiere exactamente "
            "un horno histórico"
        )

    # 5. Índices para construir el MILP.
    l = l.sort_values(
        "carga"
    ).reset_index(drop=True)

    o = o.sort_values(
        ["carga", "horno"]
    ).reset_index(drop=True)

    load_ids = l["carga"].tolist()

    furnace_ids = sorted(
        o["horno"].unique().tolist()
    )

    load_index = {
        value: index
        for index, value in enumerate(load_ids)
    }

    furnace_index = {
        value: index
        for index, value in enumerate(furnace_ids)
    }

    n = len(o)
    ni = len(load_ids)
    nj = len(furnace_ids)

    # Variables:
    # [x_0, ..., x_(n-1), Cmax]

    rows = []
    cols = []
    data = []

    for k, arc in enumerate(
        o.itertuples(index=False)
    ):
        i = load_index[arc.carga]
        j = furnace_index[arc.horno]

        # Cada carga debe tener una asignación.
        rows.append(i)
        cols.append(k)
        data.append(1.0)

        # Trabajo acumulado del horno j.
        rows.append(ni + j)
        cols.append(k)
        data.append(float(arc.duracion_min))

    # Restricciones de Cmax por horno.
    for j in range(nj):
        rows.append(ni + j)
        cols.append(n)
        data.append(-1.0)

    lower = np.concatenate([
        np.ones(ni),
        np.full(nj, -np.inf),
    ])

    upper = np.concatenate([
        np.ones(ni),
        np.zeros(nj),
    ])

    # 6. Restricción opcional de reasignaciones.
    if max_changes is not None:
        change_row = ni + nj

        for k, arc in enumerate(
            o.itertuples(index=False)
        ):
            if not bool(arc.es_horno_actual):
                rows.append(change_row)
                cols.append(k)
                data.append(1.0)

        lower = np.append(
            lower, -np.inf
        )

        upper = np.append(
            upper, float(max_changes)
        )

    # 7. Matriz dispersa de restricciones.
    A = coo_matrix(
        (data, (rows, cols)),
        shape=(len(lower), n + 1),
    ).tocsr()

    objective = np.zeros(n + 1)
    objective[-1] = 1.0

    # Todas las x_ij son enteras;
    # Cmax es una variable continua.
    integrality = np.concatenate([
        np.ones(n, dtype=int),
        [0],
    ])

    bounds = Bounds(
        np.zeros(n + 1),
        np.concatenate([
            np.ones(n),
            [np.inf],
        ]),
    )

    # 8. Resolver el MILP.
    result = milp(
        c=objective,
        integrality=integrality,
        bounds=bounds,
        constraints=LinearConstraint(
            A, lower, upper
        ),
        options={
            "time_limit": float(time_limit),
            "mip_rel_gap": float(mip_rel_gap),
        },
    )

    # 9. Comprobar existencia de una solución.
    if (
        result.x is None
        or not np.isfinite(result.x).all()
    ):
        raise RuntimeError(
            "MILP sin solución factible: "
            f"status={result.status}; "
            f"{result.message}"
        )

    binary_values = result.x[:n]

    chosen = o.loc[
        binary_values > 0.5
    ].copy()

    if (
        len(chosen) != ni
        or chosen["carga"].nunique() != ni
        or not chosen.groupby("carga").size().eq(1).all()
    ):
        raise RuntimeError(
            "El solver no devolvió una asignación válida"
        )

    if not np.allclose(
        binary_values,
        (binary_values > 0.5).astype(float),
        atol=1e-5,
    ):
        raise RuntimeError(
            "El solver devolvió variables no binarias"
        )

    n_changes = int(
        (~chosen["es_horno_actual"].astype(bool)).sum()
    )

    if (
        max_changes is not None
        and n_changes > max_changes
    ):
        raise RuntimeError(
            "La solución supera max_changes"
        )

    # 10. Calcular cargas de trabajo.
    work = (
        chosen.groupby("horno")["duracion_min"]
        .sum()
        .reindex(furnace_ids, fill_value=0)
        .astype(float)
    )

    cmax = float(work.max())

    if cmax > float(result.x[-1]) + 1e-4:
        raise RuntimeError(
            "Inconsistencia en Cmax del solver"
        )

    historical_work = (
        l.groupby("horno_actual")["duracion_min"]
        .sum()
        .reindex(furnace_ids, fill_value=0)
        .astype(float)
    )

    historical_cmax = float(
        historical_work.max()
    )

    assignments = chosen[
        [
            "carga",
            "horno",
            "duracion_min",
            "es_horno_actual",
        ]
    ].copy()

    assignments["metodo"] = "milp"

    workloads = pd.DataFrame({
        "horno": furnace_ids,
        "historical_min": historical_work.values,
        "milp_min": work.values,
    })

    # 11. Recuperar indicadores del solver.
    dual_bound = getattr(
        result, "mip_dual_bound", None
    )

    gap = getattr(
        result, "mip_gap", None
    )

    summary = pd.DataFrame([{
        "status": int(result.status),
        "mensaje_solver": str(result.message),
        "optimalidad_demostrada": (
            int(result.status) == 0
        ),
        "n_cargas": ni,
        "n_hornos": nj,
        "n_opciones": n,
        "max_changes": max_changes,
        "n_reasignaciones": n_changes,
        "cmax_historico_min": historical_cmax,
        "cmax_milp_min": cmax,
        "reduccion_simulada_pct": (
            100 * (historical_cmax - cmax)
            / historical_cmax
        ),
        "cota_solver_min": (
            float(dual_bound)
            if dual_bound is not None
            and np.isfinite(dual_bound)
            else np.nan
        ),
        "brecha_relativa_solver": (
            float(gap)
            if gap is not None
            and np.isfinite(gap)
            else np.nan
        ),
        "nodos_solver": getattr(
            result, "mip_node_count", None
        ),
        "modelo": (
            "simulado: t=0; p_ij=p_i; "
            "alternativas observadas"
        ),
    }])

    # 12. Exportación.
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    assignments.to_csv(
        output_dir / "milp_assignments.csv",
        index=False,
    )

    workloads.to_csv(
        output_dir / "milp_workloads.csv",
        index=False,
    )

    summary.to_csv(
        output_dir / "milp_summary.csv",
        index=False,
    )

    return {
        "assignments": assignments,
        "workloads": workloads,
        "summary": summary,
    }
