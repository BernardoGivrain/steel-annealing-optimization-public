
from pathlib import Path
import pandas as pd


REQUIRED_COLUMNS = [
    "carga",
    "tiempo_neto_min",
    "peso_carga_kg",
    "n_rollos",
    "n_familias",
    "horno",
    "familia_dominante",
]


VARIABLE_ROLES = {
    "peso_carga_kg": (
        "Caracteristica de carga",
        "Fija para una carga definida",
        "No minimizar el peso sin considerar la produccion.",
    ),
    "n_rollos": (
        "Caracteristica de carga",
        "Por confirmar",
        "Podria depender de la conformacion de cargas.",
    ),
    "n_familias": (
        "Caracteristica de carga",
        "Fija para una carga definida",
        "No modificar la composicion del producto sin justificacion.",
    ),
    "familia_dominante": (
        "Caracteristica del material",
        "Fija para una carga definida",
        "La familia depende del producto a tratar.",
    ),
    "horno": (
        "Posible decision operativa",
        "Por confirmar",
        "Verificar si una carga puede asignarse a distintos hornos.",
    ),
    "temp_sat_C": (
        "Posible parametro termico",
        "Por confirmar",
        "Verificar si es consigna previa o medicion posterior.",
    ),
    "tiempo_sat_min": (
        "Posible parametro termico",
        "Por confirmar",
        "Verificar si es consigna previa o tiempo realizado.",
    ),
}


def run_optimization_readiness(
    train: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Audit candidate decisions and furnace coverage."""

    missing = [
        col for col in REQUIRED_COLUMNS
        if col not in train.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if train.empty:
        raise ValueError("Empty training dataset")

    if (
        train["carga"].isna().any()
        or train["carga"].duplicated().any()
    ):
        raise ValueError("Missing or duplicated load identifiers")

    data = train.copy()

    numeric_columns = [
        "tiempo_neto_min",
        "peso_carga_kg",
        "n_rollos",
        "n_familias",
    ]

    for col in numeric_columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

    if (
        data["tiempo_neto_min"].isna().any()
        or (data["tiempo_neto_min"] <= 0).any()
    ):
        raise ValueError("Invalid cycle times")

    data["horno"] = (
        data["horno"]
        .astype("string")
        .fillna("Desconocido")
    )

    data["familia_dominante"] = (
        data["familia_dominante"]
        .astype("string")
        .fillna("Desconocida")
    )

    # 1. Inventory of candidate decision variables
    inventory = pd.DataFrame([
        {
            "variable": name,
            "rol": role,
            "controlabilidad": control,
            "observacion": note,
        }
        for name, (role, control, note)
        in VARIABLE_ROLES.items()
        if name in data.columns
    ])

    # 2. Descriptive furnace comparison
    furnace = (
        data.groupby("horno", dropna=False)
        .agg(
            n_cargas=("carga", "size"),
            tiempo_mediano_min=(
                "tiempo_neto_min", "median"
            ),
            peso_mediano_kg=(
                "peso_carga_kg", "median"
            ),
            rollos_mediana=(
                "n_rollos", "median"
            ),
        )
        .reset_index()
        .sort_values(
            "n_cargas", ascending=False
        )
    )

    # 3. Representation of each family across furnaces
    coverage = (
        data.groupby(
            ["familia_dominante", "horno"],
            dropna=False,
        )
        .size()
        .rename("n_cargas")
        .reset_index()
    )

    eligible = (
        coverage.assign(
            horno_con_muestra=(
                coverage["n_cargas"] >= 10
            ).astype(int)
        )
        .groupby("familia_dominante")[
            "horno_con_muestra"
        ]
        .sum()
        .rename("n_hornos_con_10_cargas")
        .reset_index()
    )

    coverage = coverage.merge(
        eligible,
        on="familia_dominante",
        how="left",
    )

    coverage = coverage.sort_values(
        ["familia_dominante", "horno"]
    ).reset_index(drop=True)

    # 4. Export reproducible results
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True, exist_ok=True
    )

    inventory.to_csv(
        output_dir / "decision_variable_inventory.csv",
        index=False,
    )

    furnace.to_csv(
        output_dir / "furnace_summary_train.csv",
        index=False,
    )

    coverage.to_csv(
        output_dir / "family_furnace_coverage.csv",
        index=False,
    )

    return {
        "inventory": inventory,
        "furnace": furnace,
        "coverage": coverage,
    }
