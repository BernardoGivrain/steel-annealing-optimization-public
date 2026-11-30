
"""
Resultados predictivos

Evalua el modelo Ridge ya entrenado y genera:
- Metricas en entrenamiento y prueba.
- Grafica predicho vs observado.
- Distribucion de errores.
- Importancia de variables por permutacion.
- Resumen de datos y fechas.

No modifica ni vuelve a entrenar el modelo.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from src.modeling import (
    FEATURES,
    TARGET,
    prepare_features,
)


def calculate_metrics(y_true, y_pred, name):
    return {
        "conjunto": name,
        "n_cargas": len(y_true),
        "MAE_min": mean_absolute_error(
            y_true, y_pred
        ),
        "RMSE_min": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),
        "R2": r2_score(y_true, y_pred),
    }


def run_predictive_report(
    train,
    test,
    model_path,
    output_dir,
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = joblib.load(model_path)

    train = train.copy()
    test = test.copy()

    for frame in (train, test):
        frame[TARGET] = pd.to_numeric(
            frame[TARGET], errors="coerce"
        )

        frame["fecha_produccion"] = pd.to_datetime(
            frame["fecha_produccion"],
            errors="coerce",
        )

        if (
            frame[TARGET].isna().any()
            or (frame[TARGET] <= 0).any()
            or frame["fecha_produccion"].isna().any()
        ):
            raise ValueError(
                "Tiempo neto o fechas invalidas"
            )

    if set(train["carga"]) & set(test["carga"]):
        raise ValueError(
            "Hay cargas compartidas entre train y test"
        )

    # Reproducir el filtrado usado en final_model.py.
    q1 = train[TARGET].quantile(0.25)
    q3 = train[TARGET].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    fit_train = train.loc[
        train[TARGET].between(lower, upper)
    ].copy()

    # Evaluacion sin volver a ajustar el modelo.
    x_fit = prepare_features(fit_train)
    x_train = prepare_features(train)
    x_test = prepare_features(test)

    pred_fit = model.predict(x_fit)
    pred_train = model.predict(x_train)
    pred_test = model.predict(x_test)

    metrics = pd.DataFrame([
        calculate_metrics(
            fit_train[TARGET],
            pred_fit,
            "Entrenamiento filtrado",
        ),
        calculate_metrics(
            train[TARGET],
            pred_train,
            "Entrenamiento completo",
        ),
        calculate_metrics(
            test[TARGET],
            pred_test,
            "Prueba cronologica",
        ),
    ])

    metrics.to_csv(
        out / "predictive_metrics.csv",
        index=False,
    )

    # Tabla de predicciones y errores.
    predictions = test[
        ["carga", "fecha_produccion", TARGET]
    ].copy()

    predictions["predicho_min"] = pred_test

    predictions["residuo_min"] = (
        predictions[TARGET] - pred_test
    )

    predictions["error_absoluto_min"] = (
        predictions["residuo_min"].abs()
    )

    predictions.to_csv(
        out / "predictions_test.csv",
        index=False,
    )

    # Resumen de datos.
    data_summary = pd.DataFrame([{
        "registros_agregados": (
            len(train) + len(test)
        ),
        "cargas_entrenamiento": len(train),
        "cargas_ajuste_filtrado": len(fit_train),
        "cargas_atipicas_excluidas_ajuste": (
            len(train) - len(fit_train)
        ),
        "cargas_prueba": len(test),
        "fecha_minima": min(
            train["fecha_produccion"].min(),
            test["fecha_produccion"].min(),
        ),
        "fecha_maxima": max(
            train["fecha_produccion"].max(),
            test["fecha_produccion"].max(),
        ),
        "limite_inferior_outliers_min": lower,
        "limite_superior_outliers_min": upper,
    }])

    data_summary.to_csv(
        out / "data_summary.csv",
        index=False,
    )

    # Grafica predicho contra real.
    fig, ax = plt.subplots(figsize=(7, 6))

    observed = test[TARGET].to_numpy(
        dtype=float
    )

    predicted = np.asarray(
        pred_test, dtype=float
    )

    ax.scatter(
        observed,
        predicted,
        alpha=0.65,
        s=28,
        label="Cargas de prueba",
    )

    min_value = min(
        observed.min(), predicted.min()
    )

    max_value = max(
        observed.max(), predicted.max()
    )

    ax.plot(
        [min_value, max_value],
        [min_value, max_value],
        "--",
        label="Prediccion perfecta",
    )

    ax.set_xlabel(
        "Tiempo neto observado (min)"
    )

    ax.set_ylabel(
        "Tiempo neto predicho (min)"
    )

    ax.set_title(
        "Ridge: prediccion vs observacion"
    )

    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        out / "predicted_vs_actual.png",
        dpi=220,
    )
    plt.close(fig)

    # Distribucion de residuos.
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        predictions["residuo_min"],
        bins=25,
        edgecolor="black",
    )

    ax.axvline(
        0,
        linestyle="--",
        label="Error cero",
    )

    ax.set_xlabel(
        "Residuo: observado - predicho (min)"
    )

    ax.set_ylabel("Frecuencia")
    ax.set_title(
        "Distribucion de errores de Ridge"
    )

    ax.legend()

    fig.tight_layout()
    fig.savefig(
        out / "prediction_residuals.png",
        dpi=220,
    )
    plt.close(fig)

    # Importancia predictiva mediante permutacion.
    # Se mide el incremento del MAE al permutar
    # una variable del conjunto de prueba.
    importance = permutation_importance(
        model,
        x_test,
        test[TARGET],
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=42,
        n_jobs=1,
    )

    importance_df = pd.DataFrame({
        "variable": FEATURES,
        "incremento_MAE_promedio_min": (
            importance.importances_mean
        ),
        "desviacion_incremento_MAE_min": (
            importance.importances_std
        ),
    })

    importance_df = (
        importance_df.sort_values(
            "incremento_MAE_promedio_min",
            ascending=False,
        ).reset_index(drop=True)
    )

    importance_df.to_csv(
        out / "feature_importance.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))

    plot_data = importance_df.iloc[
        ::-1
    ]

    ax.barh(
        plot_data["variable"],
        plot_data["incremento_MAE_promedio_min"],
        xerr=plot_data[
            "desviacion_incremento_MAE_min"
        ],
        capsize=3,
    )

    ax.axvline(0, linestyle="--")
    ax.set_xlabel(
        "Incremento del MAE al permutar (min)"
    )

    ax.set_title(
        "Importancia predictiva de variables"
    )

    fig.tight_layout()
    fig.savefig(
        out / "feature_importance.png",
        dpi=220,
    )
    plt.close(fig)

    return {
        "metrics": metrics,
        "importance": importance_df,
        "data_summary": data_summary,
    }
