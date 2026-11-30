
from itertools import product

import pandas as pd
import pytest

from src import scheduling_curve as sc


@pytest.fixture
def sample():
    loads = pd.DataFrame({
        "carga": ["C1", "C2", "C3"],
        "duracion_min": [5.0, 4.0, 3.0],
        "horno_actual": ["1", "1", "2"],
    })

    options = pd.DataFrame({
        "carga": ["C1", "C1", "C2", "C2", "C3"],
        "horno": ["1", "2", "1", "2", "2"],
        "duracion_min": [5, 5, 4, 4, 3],
        "es_horno_actual": [
            True, False, True, False, True
        ],
    })

    return loads, options


@pytest.fixture
def mocked_solver(monkeypatch):
    """Resuelve instancias pequeñas por enumeración."""

    def solve(
        loads,
        options,
        output_dir,
        *,
        max_changes=None,
        time_limit=120,
        mip_rel_gap=0.001,
    ):
        choices = [
            options.loc[
                options["carga"] == load, "horno"
            ].tolist()
            for load in loads["carga"]
        ]

        best = None

        for selected in product(*choices):
            changes = sum(
                chosen != original
                for chosen, original in zip(
                    selected, loads["horno_actual"]
                )
            )

            if (
                max_changes is not None
                and changes > max_changes
            ):
                continue

            work = {
                furnace: sum(
                    float(duration)
                    for chosen, duration in zip(
                        selected,
                        loads["duracion_min"],
                    )
                    if chosen == furnace
                )
                for furnace in options["horno"].unique()
            }

            cmax = max(work.values())

            if best is None or cmax < best[0]:
                best = (
                    cmax, selected, changes, work
                )

        cmax, selected, changes, work = best

        assignments = pd.DataFrame({
            "carga": loads["carga"],
            "horno": selected,
            "duracion_min": loads["duracion_min"],
            "es_horno_actual": [
                a == b
                for a, b in zip(
                    selected,
                    loads["horno_actual"],
                )
            ],
            "metodo": "milp",
        })

        workloads = pd.DataFrame({
            "horno": list(work),
            "milp_min": list(work.values()),
        })

        summary = pd.DataFrame([{
            "status": 0,
            "mensaje_solver": "optimal",
            "optimalidad_demostrada": True,
            "n_reasignaciones": changes,
            "cmax_milp_min": cmax,
            "cmax_historico_min": 9.0,
            "reduccion_simulada_pct": (
                100 * (9.0 - cmax) / 9.0
            ),
            "cota_solver_min": cmax,
            "brecha_relativa_solver": 0.0,
        }])

        return {
            "assignments": assignments,
            "workloads": workloads,
            "summary": summary,
        }

    monkeypatch.setattr(
        sc,
        "run_scheduling_milp",
        solve,
    )


def test_curve_values_and_files(
    sample, mocked_solver, tmp_path
):
    report = sc.run_scheduling_curve(
        *sample,
        tmp_path,
        k_values=[0, 1, 2, 3],
    )

    summary = report["summary"]

    assert summary["K"].tolist() == [0, 1, 2, 3]

    assert summary["cmax_min"].tolist() == [
        9, 7, 7, 7
    ]

    assert summary["n_reasignaciones"].tolist() == [
        0, 1, 1, 1
    ]

    assert summary["optimo_certificado"].all()

    assert len(report["assignments"]) == 12

    for name in (
        "curve_summary.csv",
        "curve_assignments.csv",
        "curve_makespan.png",
    ):
        assert (tmp_path / name).is_file()


def test_duplicate_k_rejected(sample, tmp_path):
    with pytest.raises(
        ValueError, match="repetidos"
    ):
        sc.run_scheduling_curve(
            *sample,
            tmp_path,
            k_values=[0, 0],
        )


def test_invalid_k_rejected(sample, tmp_path):
    with pytest.raises(
        ValueError,
        match="enteros no negativos",
    ):
        sc.run_scheduling_curve(
            *sample,
            tmp_path,
            k_values=[-1],
        )

    with pytest.raises(
        ValueError,
        match="superar",
    ):
        sc.run_scheduling_curve(
            *sample,
            tmp_path,
            k_values=[4],
        )


def test_no_solution_is_recorded(
    sample, monkeypatch, tmp_path
):
    def no_solution(**kwargs):
        raise RuntimeError(
            "MILP sin solución factible: time limit"
        )

    monkeypatch.setattr(
        sc, "run_scheduling_milp", no_solution
    )

    summary = sc.run_scheduling_curve(
        *sample,
        tmp_path,
        k_values=[0, 1],
    )["summary"]

    assert len(summary) == 2
    assert not summary["factible"].any()
    assert summary["cmax_min"].isna().all()


def test_rejects_invalid_assignment(
    sample, monkeypatch, tmp_path
):
    def bad_result(**kwargs):
        assignments = pd.DataFrame({
            "carga": ["C1", "C2", "C3"],
            "horno": ["3", "1", "2"],
            "duracion_min": [5.0, 4.0, 3.0],
        })

        workloads = pd.DataFrame({
            "milp_min": [9.0]
        })

        summary = pd.DataFrame([{
            "status": 0,
            "mensaje_solver": "optimal",
            "optimalidad_demostrada": True,
            "n_reasignaciones": 1,
            "cmax_milp_min": 9.0,
            "cmax_historico_min": 9.0,
            "reduccion_simulada_pct": 0.0,
            "cota_solver_min": 9.0,
            "brecha_relativa_solver": 0.0,
        }])

        return {
            "assignments": assignments,
            "workloads": workloads,
            "summary": summary,
        }

    monkeypatch.setattr(
        sc, "run_scheduling_milp", bad_result
    )

    with pytest.raises(
        AssertionError,
        match="no candidatos",
    ):
        sc.run_scheduling_curve(
            *sample,
            tmp_path,
            k_values=[1],
        )
