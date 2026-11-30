
"""Sensibilidad del MILP al número máximo de reasignaciones."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.scheduling_milp import run_scheduling_milp


def _ids(series):
    """Normaliza identificadores de cargas y hornos."""
    return (
        series.astype("string")
        .str.strip()
        .str.replace(r"^(\d+)\.0+$", r"\1", regex=True)
    )


def run_scheduling_sensitivity(
    loads,
    options,
    output_dir,
    *,
    max_changes=25,
    time_limit=120.0,
    mip_rel_gap=0.001,
):
    """
    Evalúa un escenario MILP con un máximo K de cambios.

    Compara la solución obtenida con la asignación
    histórica simulada, sobre la misma instancia.

    No representa ahorros industriales reales.
    """

    if (
        isinstance(max_changes, bool)
        or not isinstance(
            max_changes, (int, np.integer)
        )
        or max_changes < 0
    ):
        raise ValueError(
            "max_changes debe ser un entero no negativo"
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Resolver el problema restringido.
    # Se conserva la salida propia del MILP.
    report = run_scheduling_milp(
        loads=loads,
        options=options,
        output_dir=out / "milp",
        max_changes=int(max_changes),
        time_limit=time_limit,
        mip_rel_gap=mip_rel_gap,
    )

    assignments = report["assignments"].copy()
    workloads = report["workloads"].copy()
    solver_summary = report["summary"].iloc[0]

    # 2. Normalizar identificadores.
    original = loads[
        ["carga", "horno_actual", "duracion_min"]
    ].copy()

    original["carga"] = _ids(original["carga"])
    original["horno_actual"] = _ids(
        original["horno_actual"]
    )

    assignments["carga"] = _ids(
        assignments["carga"]
    )
    assignments["horno"] = _ids(
        assignments["horno"]
    )

    if assignments["carga"].duplicated().any():
        raise AssertionError(
            "MILP produjo cargas duplicadas"
        )

    if set(assignments["carga"]) != set(
        original["carga"]
    ):
        raise AssertionError(
            "MILP no conserva todas las cargas"
        )

    # 3. Auditar reasignaciones.
    changes = assignments[
        ["carga", "horno", "duracion_min"]
    ].merge(
        original.rename(
            columns={
                "horno_actual": "horno_historico",
                "duracion_min": "duracion_original",
            }
        ),
        on="carga",
        how="left",
        validate="one_to_one",
    )

    changes["reasignada"] = (
        changes["horno"]
        != changes["horno_historico"]
    )

    n_changed = int(
        changes["reasignada"].sum()
    )

    if n_changed > max_changes:
        raise AssertionError(
            "MILP superó el límite de reasignaciones"
        )

    if n_changed != int(
        solver_summary["n_reasignaciones"]
    ):
        raise AssertionError(
            "Conteo de reasignaciones inconsistente"
        )

    if not np.allclose(
        changes["duracion_min"].to_numpy(
            dtype=float
        ),
        changes["duracion_original"].to_numpy(
            dtype=float
        ),
        rtol=0,
        atol=1e-7,
    ):
        raise AssertionError(
            "Las duraciones de las cargas cambiaron"
        )

    changes = changes[
        [
            "carga",
            "horno_historico",
            "horno",
            "duracion_min",
            "reasignada",
        ]
    ].rename(
        columns={"horno": "horno_milp"}
    )

    changes = changes.sort_values(
        ["reasignada", "carga"],
        ascending=[False, True],
    ).reset_index(drop=True)

    # 4. Revisar las cargas de trabajo.
    historical_cmax = float(
        solver_summary["cmax_historico_min"]
    )
    constrained_cmax = float(
        solver_summary["cmax_milp_min"]
    )

    calculated_cmax = float(
        workloads["milp_min"].max()
    )

    if not np.isclose(
        calculated_cmax,
        constrained_cmax,
        rtol=0,
        atol=1e-5,
    ):
        raise AssertionError(
            "El makespan no coincide con las cargas"
        )

    if constrained_cmax > historical_cmax + 1e-5:
        raise AssertionError(
            "La solución restringida es peor "
            "que la asignación histórica factible"
        )

    total_work = float(
        original["duracion_min"].sum()
    )

    # 5. Construir resumen comparativo.
    summary = pd.DataFrame([{
        "max_reasignaciones": int(max_changes),
        "n_cargas": len(original),
        "reasignaciones_realizadas": n_changed,
        "pct_cargas_reasignadas": (
            100.0 * n_changed / len(original)
        ),
        "trabajo_total_min": total_work,
        "cmax_historico_min": historical_cmax,
        "cmax_restringido_min": constrained_cmax,
        "cmax_historico_h": historical_cmax / 60.0,
        "cmax_restringido_h": constrained_cmax / 60.0,
        "reduccion_absoluta_min": (
            historical_cmax - constrained_cmax
        ),
        "reduccion_simulada_pct": (
            100.0
            * (historical_cmax - constrained_cmax)
            / historical_cmax
        ),
        "status_solver": int(
            solver_summary["status"]
        ),
        "optimalidad_demostrada": bool(
            solver_summary["optimalidad_demostrada"]
        ),
        "cota_solver_min": solver_summary[
            "cota_solver_min"
        ],
        "brecha_relativa_solver": solver_summary[
            "brecha_relativa_solver"
        ],
        "tiempo_limite_s": float(time_limit),
        "escenario": (
            "simulado: t=0; p_ij=p_i; "
            "hornos con evidencia historica"
        ),
    }])

    # 6. Guardar resultados.
    summary.to_csv(
        out / "sensitivity_comparison.csv",
        index=False,
    )

    changes.to_csv(
        out / "sensitivity_assignments.csv",
        index=False,
    )

    workloads.to_csv(
        out / "sensitivity_workloads.csv",
        index=False,
    )

    return {
        "summary": summary,
        "assignments": changes,
        "workloads": workloads,
        "solver": report,
    }
