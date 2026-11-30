
"""Ejecutar recocido simulado en la instancia actual."""

from pathlib import Path

import pandas as pd

from src.scheduling_sa import run_scheduling_sa


ROOT = Path(__file__).resolve().parent

SCHEDULING_DIR = (
    ROOT / "results" / "scheduling"
)

OUTPUT_DIR = (
    ROOT / "results" / "scheduling_sa_k25"
)


def main():
    loads = pd.read_csv(
        SCHEDULING_DIR / "scheduling_loads.csv",
        dtype={"carga": "string", "horno_actual": "string"},
    )

    options = pd.read_csv(
        SCHEDULING_DIR / "scheduling_options.csv",
        dtype={"carga": "string", "horno": "string"},
    )

    report = run_scheduling_sa(
        loads=loads,
        options=options,
        output_dir=OUTPUT_DIR,
        max_changes=25,
        iterations=30000,
        initial_temperature=300.0,
        cooling_rate=0.9997,
        seed=42,
    )

    summary = report["summary"].iloc[0]

    print("\n=== RECOCIDO SIMULADO ===")
    print(f"Cargas: {summary['n_cargas']}")
    print(f"Hornos: {summary['n_hornos']}")
    print(f"Opciones: {summary['n_opciones']}")
    print(
        "Reasignaciones:",
        summary["n_reasignaciones"],
    )
    print(
        "Makespan historico:",
        f"{summary['cmax_historico_min'] / 60:.2f} h",
    )
    print(
        "Makespan SA:",
        f"{summary['cmax_sa_min'] / 60:.2f} h",
    )
    print(
        "Reduccion simulada:",
        f"{summary['reduccion_simulada_pct']:.2f}%",
    )
    print(
        "Tiempo computacional:",
        f"{summary['tiempo_ejecucion_s']:.2f} s",
    )
    print("\nResultados:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
