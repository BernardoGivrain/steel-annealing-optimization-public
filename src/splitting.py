
import pandas as pd


def temporal_train_test_split(
    loads: pd.DataFrame,
    train_fraction: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split industrial loads chronologically.

    Earlier loads are used for training.
    Later loads are reserved for final evaluation.
    """

    required = [
        "carga",
        "fecha_produccion",
        "tiempo_neto_min",
    ]

    missing = [
        col for col in required
        if col not in loads.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not 0 < train_fraction < 1:
        raise ValueError(
            "train_fraction must be between 0 and 1"
        )

    data = loads.copy()

    if data["carga"].isna().any():
        raise ValueError("Missing load identifiers")

    if data["carga"].duplicated().any():
        raise ValueError("Duplicated load identifiers")

    data["fecha_produccion"] = pd.to_datetime(
        data["fecha_produccion"],
        errors="coerce",
    )

    if data["fecha_produccion"].isna().any():
        raise ValueError(
            "Missing or invalid production dates"
        )

    data["tiempo_neto_min"] = pd.to_numeric(
        data["tiempo_neto_min"],
        errors="coerce",
    )

    if (
        data["tiempo_neto_min"].isna().any()
        or (data["tiempo_neto_min"] <= 0).any()
    ):
        raise ValueError(
            "Invalid net cycle times"
        )

    data = data.sort_values(
        ["fecha_produccion", "carga"],
        kind="stable",
    ).reset_index(drop=True)

    n_train = int(len(data) * train_fraction)

    if n_train == 0 or n_train == len(data):
        raise ValueError(
            "Not enough observations for both subsets"
        )

    train = data.iloc[:n_train].copy()
    test = data.iloc[n_train:].copy()

    assert set(train["carga"]).isdisjoint(
        set(test["carga"])
    )

    assert (
        train["fecha_produccion"].max()
        <= test["fecha_produccion"].min()
    )

    return train, test
