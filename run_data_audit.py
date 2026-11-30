
"""Run the non-destructive source-data lineage audit locally.

Run from repository root:
    python run_data_audit.py
"""

from pathlib import Path

from src.data_processing import (
    load_data,
    build_load_dataset,
)

from src.data_lineage_audit import (
    run_data_lineage_audit,
)


ROOT = Path(__file__).resolve().parent

RAW = (
    ROOT
    / "data"
    / "raw"
    / "recocido_Tec.xlsx"
)

OUT = (
    ROOT
    / "results"
    / "data_lineage_audit"
)


def main():
    raw = load_data(RAW)

    loads = build_load_dataset(raw)

    report = run_data_lineage_audit(
        raw,
        loads,
        OUT,
    )

    print("\nAUDITORIA DE TRAZABILIDAD")

    print(
        report["summary"]
        .T.to_string(header=False)
    )

    print(
        "\nReportes locales "
        "(datos confidenciales):",
        OUT,
    )


if __name__ == "__main__":
    main()
