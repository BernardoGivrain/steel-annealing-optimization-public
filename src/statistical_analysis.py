"""Exploratory correlation and PCA on training loads only.

The response variable is never included in PCA fitting.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

PREDICTORS = ["peso_carga_kg", "n_rollos", "n_familias"]
TARGET = "tiempo_neto_min"


def run_statistical_analysis(train: pd.DataFrame, output_dir: str | Path) -> dict:
    """Generate training-only Spearman correlations and standardized PCA reports."""
    required = ["carga", "fecha_produccion", TARGET, *PREDICTORS]
    missing_columns = [col for col in required if col not in train.columns]
    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")
    if len(train) < 10:
        raise ValueError("At least 10 training loads are required")
    if train["carga"].isna().any() or train["carga"].duplicated().any():
        raise ValueError("Missing or duplicated load identifiers")
    dates = pd.to_datetime(train["fecha_produccion"], errors="coerce")
    if dates.isna().any():
        raise ValueError("Invalid production dates")

    numeric = train[[*PREDICTORS, TARGET]].apply(pd.to_numeric, errors="coerce")
    if numeric[TARGET].isna().any() or (numeric[TARGET] <= 0).any():
        raise ValueError("Invalid target values")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values are not supported")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    missing_report = pd.DataFrame({
        "variable": PREDICTORS,
        "n_faltantes": [int(numeric[col].isna().sum()) for col in PREDICTORS],
        "porcentaje_faltante": [float(numeric[col].isna().mean() * 100) for col in PREDICTORS],
    })
    missing_report.to_csv(output_dir / "predictor_missingness.csv", index=False)

    # Pairwise-complete, univariate rank correlations; descriptive, not causal.
    correlation = numeric.corr(method="spearman")
    correlation.to_csv(output_dir / "spearman_train.csv", index_label="variable")
    target_correlation = (
        correlation[TARGET]
        .drop(index=TARGET)
        .rename("rho_spearman")
        .reset_index()
        .rename(columns={"index": "variable"})
    )
    target_correlation["magnitud_absoluta"] = target_correlation["rho_spearman"].abs()
    target_correlation = target_correlation.sort_values(
        "magnitud_absoluta", ascending=False, na_position="last"
    ).reset_index(drop=True)
    target_correlation.to_csv(output_dir / "correlation_with_target.csv", index=False)

    # Remove only features without variability or with no observations.
    pca_columns = [
        col for col in PREDICTORS
        if numeric[col].notna().any() and numeric[col].nunique(dropna=True) > 1
    ]
    if len(pca_columns) < 2:
        raise ValueError("PCA requires at least two varying numeric predictors")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imputed = imputer.fit_transform(numeric[pca_columns])
    x_scaled = scaler.fit_transform(x_imputed)
    pca = PCA(n_components=len(pca_columns))
    components = pca.fit_transform(x_scaled)
    pc_names = [f"PC{i + 1}" for i in range(len(pca_columns))]

    variance = pd.DataFrame({
        "componente": pc_names,
        "varianza_explicada": pca.explained_variance_ratio_,
        "varianza_acumulada": np.cumsum(pca.explained_variance_ratio_),
    })
    variance.to_csv(output_dir / "pca_explained_variance.csv", index=False)

    # These are component coefficients (eigenvector weights), not variable-PC correlations.
    coefficients = pd.DataFrame(pca.components_.T, index=pca_columns, columns=pc_names)
    coefficients.to_csv(output_dir / "pca_component_coefficients.csv", index_label="variable")

    scores = pd.DataFrame(components, columns=pc_names)
    scores.insert(0, "carga", train["carga"].to_numpy())
    scores.to_csv(output_dir / "pca_scores_train.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 5))
    image = ax.imshow(correlation.to_numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(correlation.columns)), correlation.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(correlation.index)), correlation.index)
    fig.colorbar(image, ax=ax, label="Spearman rho")
    ax.set_title("Correlaciones de Spearman (entrenamiento)")
    fig.tight_layout()
    fig.savefig(output_dir / "spearman_heatmap.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(pc_names, variance["varianza_explicada"].to_numpy() * 100)
    ax.plot(pc_names, variance["varianza_acumulada"].to_numpy() * 100, marker="o")
    ax.set_ylim(0, 105)
    ax.set_ylabel("Porcentaje de varianza (%)")
    ax.set_title("PCA: varianza explicada y acumulada")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_explained_variance.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5))
    scatter = ax.scatter(
        components[:, 0], components[:, 1],
        c=numeric[TARGET].to_numpy(), cmap="viridis", alpha=0.7, s=18
    )
    ax.set_xlabel(f"PC1 ({variance.loc[0, 'varianza_explicada']:.1%})")
    ax.set_ylabel(f"PC2 ({variance.loc[1, 'varianza_explicada']:.1%})")
    ax.set_title("Proyección PCA; color = tiempo neto")
    fig.colorbar(scatter, ax=ax, label="Tiempo neto (min)")
    fig.tight_layout()
    fig.savefig(output_dir / "pca_projection.png", dpi=180)
    plt.close(fig)

    return {
        "correlation_with_target": target_correlation,
        "explained_variance": variance,
        "component_coefficients": coefficients,
        "pca_predictors": pca_columns,
        "n_loads": len(train),
    }
