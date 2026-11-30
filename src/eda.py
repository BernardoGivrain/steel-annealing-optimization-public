
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


NUMERIC_COLUMNS = [
    "tiempo_neto_min",
    "peso_carga_kg",
    "n_rollos",
    "espesor_ponderado_mm",
    "ancho_ponderado_mm",
    "temp_sat_C",
    "tiempo_sat_min",
]


def run_eda(
    loads: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Generate descriptive statistics and EDA figures."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required = NUMERIC_COLUMNS + ["horno", "carga"]
    missing = [c for c in required if c not in loads.columns]

    if missing:
        raise ValueError(f"Missing EDA columns: {missing}")

    data = loads.copy()

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    # 1. Descriptive statistics
    summary = data[NUMERIC_COLUMNS].describe().T
    summary.to_csv(
        output_dir / "descriptive_statistics.csv"
    )

    # 2. Missing values
    missing_report = pd.DataFrame({
        "missing_count": data.isna().sum(),
        "missing_percent": data.isna().mean() * 100,
    }).sort_values("missing_percent", ascending=False)

    missing_report.to_csv(
        output_dir / "missing_values.csv"
    )

    # 3. Correlations (exploratory only)
    correlations = data[NUMERIC_COLUMNS].corr(
        method="spearman"
    )

    correlations.to_csv(
        output_dir / "spearman_correlations.csv"
    )

    sns.set_theme(style="whitegrid")

    # 4. Net cycle time distribution
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data=data,
        x="tiempo_neto_min",
        bins=30,
        kde=True,
        ax=ax,
    )

    ax.set(
        title="Distribution of net annealing cycle time",
        xlabel="Net cycle time (min)",
        ylabel="Number of loads",
    )

    fig.tight_layout()
    fig.savefig(
        output_dir / "01_time_distribution.png",
        dpi=200,
    )
    plt.close(fig)

    # 5. Load weight vs. cycle time
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.scatterplot(
        data=data,
        x="peso_carga_kg",
        y="tiempo_neto_min",
        alpha=0.55,
        ax=ax,
    )

    ax.set(
        title="Load weight vs. net cycle time",
        xlabel="Load weight (kg)",
        ylabel="Net cycle time (min)",
    )

    fig.tight_layout()
    fig.savefig(
        output_dir / "02_weight_vs_time.png",
        dpi=200,
    )
    plt.close(fig)

    # 6. Cycle time by furnace
    furnace_data = data.dropna(
        subset=["horno", "tiempo_neto_min"]
    ).copy()

    if not furnace_data.empty:
        furnace_data["horno"] = (
            furnace_data["horno"].astype(str)
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        sns.boxplot(
            data=furnace_data,
            x="horno",
            y="tiempo_neto_min",
            ax=ax,
        )

        ax.set(
            title="Net cycle time by furnace",
            xlabel="Furnace",
            ylabel="Net cycle time (min)",
        )

        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(
            output_dir / "03_furnace_comparison.png",
            dpi=200,
        )
        plt.close(fig)

    # 7. Correlation heatmap
    fig, ax = plt.subplots(figsize=(9, 7))

    sns.heatmap(
        correlations,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
    )

    ax.set_title("Spearman correlation matrix")

    fig.tight_layout()
    fig.savefig(
        output_dir / "04_correlations.png",
        dpi=200,
    )
    plt.close(fig)

    return {
        "n_loads": len(data),
        "n_furnaces": data["horno"].nunique(),
        "missing_values": missing_report,
        "descriptive_statistics": summary,
        "correlations": correlations,
    }
