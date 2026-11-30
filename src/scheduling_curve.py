
"""Curva de sensibilidad MILP al presupuesto de reasignaciones.

Las opciones son históricamente observadas, no certificadas.
Se supone p_ij = p_i y disponibilidad simultánea en t=0.
"""

from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.scheduling_milp import run_scheduling_milp


DEFAULT_K_VALUES = (
    0, 5, 10, 15, 20, 25, 35, 50, 75, 112
)


def _normalize(values):
    return (
        values.astype("string")
        .str.strip()
        .str.replace(
            r"^(\d+)\.0+$", r"\1", regex=True
        )
    )


def _validate_inputs(loads, options, ks):
    required_loads = {
        "carga", "horno_actual", "duracion_min"
    }
    required_options = {
        "carga", "horno", "duracion_min",
        "es_horno_actual"
    }

    for name, frame, columns in (
        ("loads", loads, required_loads),
        ("options", options, required_options),
    ):
        missing = columns - set(frame.columns)
        if missing:
            raise ValueError(
                f"{name}: faltan columnas {sorted(missing)}"
            )
        if frame.empty:
            raise ValueError(f"{name} está vacío")

    if not ks or any(
        isinstance(k, (bool, np.bool_))
        or not isinstance(k, (int, np.integer))
        or k < 0
        for k in ks
    ):
        raise ValueError(
            "k_values debe contener enteros no negativos"
        )

    if len(set(ks)) != len(ks):
        raise ValueError(
            "k_values contiene valores repetidos"
        )

    l = loads.copy()
    o = options.copy()

    l["carga"] = _normalize(l["carga"])
    l["horno_actual"] = _normalize(l["horno_actual"])
    o["carga"] = _normalize(o["carga"])
    o["horno"] = _normalize(o["horno"])

    if (
        l["carga"].isna().any()
        or l["carga"].eq("").any()
        or l["carga"].duplicated().any()
    ):
        raise ValueError(
            "loads: identificadores inválidos o repetidos"
        )

    if (
        o[["carga", "horno"]].isna().any().any()
        or o[["carga", "horno"]].eq("").any().any()
    ):
        raise ValueError(
            "options: identificadores inválidos"
        )

    if o.duplicated(["carga", "horno"]).any():
        raise ValueError(
            "options: parejas carga-horno repetidas"
        )

    if set(l["carga"]) != set(o["carga"]):
        raise ValueError(
            "Las cargas de loads y options no coinciden"
        )

    if any(k > len(l) for k in ks):
        raise ValueError(
            "k_values no debe superar el número de cargas"
        )

    return l, o


def _audit_assignment(assignments, loads, options, k):
    a = assignments.copy()
    a["carga"] = _normalize(a["carga"])
    a["horno"] = _normalize(a["horno"])

    if (
        len(a) != len(loads)
        or a["carga"].duplicated().any()
        or set(a["carga"]) != set(loads["carga"])
    ):
        raise AssertionError(
            "Asignación incompleta o duplicada"
        )

    allowed = set(
        zip(options["carga"], options["horno"])
    )

    selected = set(
        zip(a["carga"], a["horno"])
    )

    if not selected.issubset(allowed):
        raise AssertionError(
            "La solución contiene hornos no candidatos"
        )

    check = a.merge(
        loads[
            ["carga", "horno_actual", "duracion_min"]
        ],
        on="carga",
        validate="one_to_one",
        suffixes=("_sol", "_orig"),
    )

    if not np.allclose(
        check["duracion_min_sol"].astype(float),
        check["duracion_min_orig"].astype(float),
        atol=1e-6,
        rtol=0,
    ):
        raise AssertionError(
            "Las duraciones cambiaron"
        )

    changes = int(
        check["horno"].ne(
            check["horno_actual"]
        ).sum()
    )

    if changes > k:
        raise AssertionError(
            "Se superó el presupuesto de cambios"
        )

    return changes


def _draw_plot(summary, path):
    fig, ax = plt.subplots(figsize=(8.5, 5))

    valid = summary.loc[
        summary["factible"]
    ].sort_values("K")

    if not valid.empty:
        ax.plot(
            valid["K"],
            valid["cmax_h"],
            marker="o",
            label="Mejor solución factible",
        )

        certified = valid.loc[
            valid["optimo_certificado"]
        ]

        if not certified.empty:
            ax.scatter(
                certified["K"],
                certified["cmax_h"],
                marker="s",
                label="Óptimo certificado",
                zorder=3,
            )

    ax.set_xlabel(
        "Máximo de reasignaciones permitido (K)"
    )
    ax.set_ylabel(
        "Makespan simulado (horas)"
    )
    ax.set_title(
        "Curva de sensibilidad MILP"
    )
    ax.grid(alpha=0.3)

    if not valid.empty:
        ax.legend()

    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run_scheduling_curve(
    loads,
    options,
    output_dir,
    *,
    k_values=DEFAULT_K_VALUES,
    time_limit=120.0,
    mip_rel_gap=0.001,
    continue_on_no_solution=True,
):
    """Resuelve el MILP independientemente para cada K."""

    ks = tuple(k_values)
    l, o = _validate_inputs(loads, options, ks)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    total_work = float(
        pd.to_numeric(
            l["duracion_min"], errors="raise"
        ).sum()
    )

    records = []
    all_assignments = []

    for k in ks:
        print(
            f"[MILP curva] Resolviendo K={k}...",
            flush=True,
        )

        started = perf_counter()

        try:
            report = run_scheduling_milp(
                loads=l,
                options=o,
                output_dir=out / f"k_{k:03d}",
                max_changes=int(k),
                time_limit=time_limit,
                mip_rel_gap=mip_rel_gap,
            )

        except RuntimeError as err:
            if (
                not continue_on_no_solution
                or "MILP sin solución factible"
                not in str(err)
            ):
                raise

            records.append({
                "K": int(k),
                "factible": False,
                "optimo_certificado": False,
                "status_solver": np.nan,
                "mensaje_solver": str(err),
                "tiempo_ejecucion_s": (
                    perf_counter() - started
                ),
                "n_reasignaciones": np.nan,
                "cmax_min": np.nan,
                "cmax_h": np.nan,
                "cmax_historico_min": np.nan,
                "reduccion_simulada_pct": np.nan,
                "cota_solver_min": np.nan,
                "brecha_relativa_solver": np.nan,
            })

            print(
                f"[MILP curva] K={k}: "
                "sin solución factible reportada",
                flush=True,
            )
            continue

        elapsed = perf_counter() - started

        solver_row = report["summary"].iloc[0]
        assignments = report["assignments"].copy()

        changes = _audit_assignment(
            assignments, l, o, k
        )

        if changes != int(
            solver_row["n_reasignaciones"]
        ):
            raise AssertionError(
                "Conteo de reasignaciones inconsistente"
            )

        if not np.isclose(
            float(assignments["duracion_min"].sum()),
            total_work,
            atol=1e-5,
            rtol=0,
        ):
            raise AssertionError(
                "Trabajo total no conservado"
            )

        cmax = float(
            solver_row["cmax_milp_min"]
        )

        calculated_cmax = float(
            report["workloads"]["milp_min"].max()
        )

        if not np.isclose(
            cmax,
            calculated_cmax,
            atol=1e-5,
            rtol=0,
        ):
            raise AssertionError(
                "Makespan no coincide con workloads"
            )

        status = int(
            solver_row["status"]
        )

        records.append({
            "K": int(k),
            "factible": True,
            "optimo_certificado": bool(
                solver_row["optimalidad_demostrada"]
            ),
            "status_solver": status,
            "mensaje_solver": str(
                solver_row["mensaje_solver"]
            ),
            "tiempo_ejecucion_s": elapsed,
            "n_reasignaciones": changes,
            "cmax_min": cmax,
            "cmax_h": cmax / 60.0,
            "cmax_historico_min": float(
                solver_row["cmax_historico_min"]
            ),
            "reduccion_simulada_pct": float(
                solver_row["reduccion_simulada_pct"]
            ),
            "cota_solver_min": float(
                solver_row["cota_solver_min"]
            ),
            "brecha_relativa_solver": float(
                solver_row["brecha_relativa_solver"]
            ),
        })

        assignments["K"] = int(k)
        all_assignments.append(assignments)

        print(
            f"[MILP curva] K={k}: "
            f"Cmax={cmax:.2f} min, "
            f"cambios={changes}, status={status}",
            flush=True,
        )

    summary = pd.DataFrame.from_records(
        records
    ).sort_values("K").reset_index(drop=True)

    # Los óptimos certificados no pueden empeorar
    # cuando aumenta el conjunto factible.
    certified = summary.loc[
        summary["optimo_certificado"]
    ].sort_values("K")

    if (
        len(certified) > 1
        and (
            certified["cmax_min"]
            .diff()
            .dropna() > 1e-4
        ).any()
    ):
        raise AssertionError(
            "La curva de óptimos certificados "
            "no es monótona"
        )

    summary.to_csv(
        out / "curve_summary.csv",
        index=False,
    )

    if all_assignments:
        combined = pd.concat(
            all_assignments,
            ignore_index=True,
        )
    else:
        combined = pd.DataFrame(
            columns=[
                "carga", "horno", "duracion_min",
                "es_horno_actual", "metodo", "K",
            ]
        )

    combined.to_csv(
        out / "curve_assignments.csv",
        index=False,
    )

    _draw_plot(
        summary,
        out / "curve_makespan.png",
    )

    return {
        "summary": summary,
        "assignments": combined,
    }
    