
"""Analisis descriptivo de errores del modelo predictivo.

Utiliza predicciones cronologicas ya existentes.
No reentrena el modelo ni modifica los datos originales.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def run_predictive_error_analysis(
    predictions: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Calcula metricas de error globales y por intervalos."""

    required = {
        "carga",
        "tiempo_neto_min",
        "prediccion_min",
    }

    missing = required - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Faltan columnas: {sorted(missing)}"
        )

    data = predictions.copy()

    if (
        data.empty
        or data["carga"].isna().any()
        or data["carga"].duplicated().any()
    ):
        raise ValueError(
            "Identificadores de carga vacios o duplicados"
        )

    # 1. Validar los tiempos.
    for col in ("tiempo_neto_min", "prediccion_min"):

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce",
        )

        values = data[col].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Valores no finitos en {col}"
            )

    if (data["tiempo_neto_min"] <= 0).any():
        raise ValueError(
            "El tiempo observado debe ser positivo"
        )

    if (data["prediccion_min"] <= 0).any():
        raise ValueError(
            "La prediccion debe ser positiva"
        )

    # 2. Calcular residuos.
    # Positivo = subestimacion.
    # Negativo = sobreestimacion.
    data["residuo_min"] = (
        data["tiempo_neto_min"]
        - data["prediccion_min"]
    )

    data["error_absoluto_min"] = (
        data["residuo_min"].abs()
    )

    data["error_cuadrado_min2"] = (
        data["residuo_min"] ** 2
    )

    errors = data[
        "residuo_min"
    ].to_numpy(dtype=float)

    abs_errors = np.abs(errors)

    # 3. Estadisticas globales.
    metrics = pd.DataFrame([{
        "n_cargas": len(data),

        "sesgo_medio_min": float(
            np.mean(errors)
        ),

        "mediana_residuo_min": float(
            np.median(errors)
        ),

        "mae_min": float(
            np.mean(abs_errors)
        ),

        "rmse_min": float(
            np.sqrt(np.mean(errors**2))
        ),

        "p50_error_absoluto_min": float(
            np.percentile(abs_errors, 50)
        ),

        "p90_error_absoluto_min": float(
            np.percentile(abs_errors, 90)
        ),

        "p95_error_absoluto_min": float(
            np.percentile(abs_errors, 95)
        ),

        "porcentaje_error_hasta_120_min": float(
            100 * np.mean(abs_errors <= 120)
        ),

        "porcentaje_error_hasta_240_min": float(
            100 * np.mean(abs_errors <= 240)
        ),

        "porcentaje_subestimadas": float(
            100 * np.mean(errors > 0)
        ),

        "porcentaje_sobreestimadas": float(
            100 * np.mean(errors < 0)
        ),
    }])

    # 4. Clasificar por duracion observada.
    # Son limites exploratorios, no industriales.
    # right=False incluye el extremo inferior.
    data["intervalo_duracion"] = pd.cut(
        data["tiempo_neto_min"],
        bins=[
            -np.inf,
            2100,
            2500,
            np.inf,
        ],
        labels=[
            "Corta (<2100)",
            "Intermedia (2100-2499)",
            "Larga (>=2500)",
        ],
        right=False,
    )

    # 5. Calcular errores por intervalo.
    rows = []

    for label, group in data.groupby(
        "intervalo_duracion",
        observed=True,
        sort=True,
    ):

        e = group[
            "residuo_min"
        ].to_numpy(dtype=float)

        ae = np.abs(e)

        rows.append({
            "intervalo": str(label),

            "n_cargas": len(group),

            "tiempo_observado_minimo": float(
                group["tiempo_neto_min"].min()
            ),

            "tiempo_observado_maximo": float(
                group["tiempo_neto_min"].max()
            ),

            "sesgo_medio_min": float(
                np.mean(e)
            ),

            "mae_min": float(
                np.mean(ae)
            ),

            "rmse_min": float(
                np.sqrt(np.mean(e**2))
            ),

            "p90_error_absoluto_min": float(
                np.percentile(ae, 90)
            ),

            "porcentaje_error_hasta_120_min": float(
                100 * np.mean(ae <= 120)
            ),

            "porcentaje_error_hasta_240_min": float(
                100 * np.mean(ae <= 240)
            ),
        })

    segments = pd.DataFrame(rows)

    # 6. Crear carpeta de salida.
    out = Path(output_dir)
    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Guardar las tablas.
    data.to_csv(
        out / "diagnostico_residuos_carga.csv",
        index=False,
    )

    metrics.to_csv(
        out / "resumen_errores.csv",
        index=False,
    )

    segments.to_csv(
        out / "errores_por_intervalo.csv",
        index=False,
    )

    # 7. Grafica: residuos contra duracion.
    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    ax.scatter(
        data["tiempo_neto_min"],
        data["residuo_min"],
        alpha=0.65,
    )

    ax.axhline(
        0,
        linestyle="--",
        label="Residuo cero",
    )

    for bound in (2100, 2500):
        ax.axvline(
            bound,
            linestyle=":",
            alpha=0.45,
        )

    ax.set_xlabel(
        "Tiempo neto observado (min)"
    )

    ax.set_ylabel(
        "Residuo: observado - predicho (min)"
    )

    ax.set_title(
        "Residuos frente a duracion observada"
    )

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        out / "residuos_vs_duracion.png",
        dpi=220,
    )

    plt.close(fig)

    # 8. Grafica: MAE por intervalo.
    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    ax.bar(
        segments["intervalo"],
        segments["mae_min"],
    )

    ax.set_xlabel(
        "Intervalo de duracion observada"
    )

    ax.set_ylabel("MAE (min)")

    ax.set_title(
        "Error absoluto medio por intervalo"
    )

    ax.tick_params(
        axis="x",
        rotation=12,
    )

    fig.tight_layout()

    fig.savefig(
        out / "mae_por_intervalo.png",
        dpi=220,
    )

    plt.close(fig)

    return {
        "summary": metrics,
        "segments": segments,
        "predictions": data,
    }
