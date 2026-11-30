"""Reproduce las diez figuras del reporte desde datos y modelos del proyecto.

No publica identificadores de carga ni los datos industriales originales.
Ejecutar al final de main.py, cuando ya existan los resultados de MILP, GA
(K=25), curva MILP y Ridge. La comparación CV se recalcula en entrenamiento.
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit

from src.modeling import FEATURES, TARGET, make_model, prepare_features
from src.rsm_analysis import make_ols_model

EXPECTED = (
    "distribucion_tiempo.png",
    "peso_vs_tiempo.png",
    "correlaciones_entrenamiento.png",
    "comparacion_modelos_cv.png",
    "predicted_vs_actual.png",
    "prediction_residuals.png",
    "mae_por_intervalo.png",
    "importancia_permutacion.png",
    "comparacion_makespan.png",
    "curva_sensibilidad.png",
)


def _csv(path: Path, columns: tuple[str, ...] = ()) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Falta {path}. Ejecuta primero las etapas correspondientes en main.py."
        )
    df = pd.read_csv(path)
    missing = set(columns) - set(df.columns)
    if missing:
        raise ValueError(f"Columnas ausentes en {path}: {sorted(missing)}")
    return df


def _finish(fig, out: Path, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(out / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _time_cv(train: pd.DataFrame) -> pd.DataFrame:
    """Compara modelos dentro del entrenamiento, con filtrado por fold."""
    required = ["fecha_produccion", TARGET] + FEATURES
    if any(c not in train for c in required):
        raise ValueError("Entrenamiento sin variables necesarias para la CV")
    data = train.copy()
    data["fecha_produccion"] = pd.to_datetime(data["fecha_produccion"])
    data = data.sort_values(["fecha_produccion", "carga"]).reset_index(drop=True)
    x, y = prepare_features(data), pd.to_numeric(data[TARGET])

    constructors = {
        "Mediana": lambda: make_model("Mediana"),
        "Ridge": lambda: make_model("Ridge"),
        "Regresión múltiple": lambda: make_ols_model(quadratic=False),
        "RSM cuadrática": lambda: make_ols_model(quadratic=True),
        "Random Forest": lambda: make_model("Random Forest"),
        "Gradient Boosting": lambda: make_model("Gradient Boosting"),
    }
    rows = []
    for fold, (fit, val) in enumerate(TimeSeriesSplit(n_splits=4).split(x), 1):
        yt = y.iloc[fit]
        q1, q3 = yt.quantile([0.25, 0.75])
        filtered = fit[yt.between(q1 - 1.5 * (q3 - q1),
                                  q3 + 1.5 * (q3 - q1)).to_numpy()]
        if len(filtered) < 15:
            raise ValueError("Muy pocas cargas tras filtrado temporal")
        for name, factory in constructors.items():
            for flag in ([False] if name == "Mediana" else [False, True]):
                idx = filtered if flag else fit
                model = factory()
                model.fit(x.iloc[idx], y.iloc[idx])
                mae = mean_absolute_error(y.iloc[val], model.predict(x.iloc[val]))
                rows.append({"particion": fold, "modelo": name,
                             "filtrado": flag, "mae_min": float(mae),
                             "n_ajuste": len(idx), "n_validacion": len(val)})
    return pd.DataFrame(rows)


def run_report_figures(
    loads: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    results_dir: str | Path,
    output_dir: str | Path,
) -> pd.DataFrame:
    """Genera todas las figuras y una tabla de trazabilidad de origen.

    No altera los conjuntos recibidos, ni reentrena el Ridge final.
    Recalcula únicamente los modelos de validación cruzada para la figura 4.
    """
    root, out = Path(results_dir), Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12,
                         "figure.figsize": (8, 5), "axes.grid": False})
    manifest = []

    def trace(number, filename, source, population):
        manifest.append({"figura": number, "archivo": filename,
                         "fuente": source, "poblacion": population})

    # Figura 1: distribucion de tiempo, 825 cargas.
    t = pd.to_numeric(loads[TARGET], errors="coerce").dropna()
    fig, ax = plt.subplots()
    ax.hist(t, bins=30, edgecolor="white", linewidth=0.6)
    ax.set(xlabel="Tiempo neto del ciclo (min)", ylabel="Número de cargas",
           title="Distribución del tiempo neto del recocido")
    ax.grid(axis="y", alpha=0.2)
    _finish(fig, out, EXPECTED[0]); trace(1, EXPECTED[0], "cargas agregadas", len(t))

    # Figura 2: peso en KG, sin cambio de unidades.
    w = pd.to_numeric(loads["peso_carga_kg"], errors="coerce")
    mask = w.notna() & pd.to_numeric(loads[TARGET], errors="coerce").notna()
    fig, ax = plt.subplots()
    ax.scatter(w[mask], loads.loc[mask, TARGET], alpha=0.45, s=20)
    ax.set(xlabel="Peso de carga (kg)", ylabel="Tiempo neto del ciclo (min)",
           title="Peso de carga y duración neta")
    ax.grid(alpha=0.2)
    _finish(fig, out, EXPECTED[1]); trace(2, EXPECTED[1], "cargas agregadas", int(mask.sum()))

    # Figura 3: correlacion Spearman calculada SOLO en entrenamiento.
    predictors = ["peso_carga_kg", "n_rollos", "n_familias"]
    corr_data = train[predictors + [TARGET]].apply(pd.to_numeric, errors="coerce")
    rho = corr_data.corr(method="spearman")[TARGET].drop(TARGET)
    rho.rename("rho_spearman").to_csv(out / "correlaciones_reporte.csv")
    names = {"peso_carga_kg": "Peso de carga", "n_rollos": "Número de materiales",
             "n_familias": "Número de familias"}
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh([names[x] for x in rho.index[::-1]], rho.values[::-1])
    ax.axvline(0, color="black", linewidth=0.7)
    ax.set(xlabel="Coeficiente de Spearman (adimensional)",
           title="Correlaciones con la duración neta (entrenamiento)")
    ax.set_xlim(min(-0.08, float(rho.min()) - 0.04), max(0.7, float(rho.max()) + 0.05))
    _finish(fig, out, EXPECTED[2]); trace(3, EXPECTED[2], "train; Spearman", len(train))

    # Figura 4: CV completa y reproducible, incluyendo arboles con filtro.
    cv = _time_cv(train)
    cv.to_csv(out / "cv_modelos_particiones.csv", index=False)
    summary = (cv.groupby(["modelo", "filtrado"])["mae_min"]
               .agg(mae_promedio_min="mean", mae_desviacion_min="std")
               .reset_index())
    summary.to_csv(out / "cv_modelos_resumen.csv", index=False)
    order = ["Mediana", "Ridge", "Regresión múltiple", "RSM cuadrática",
             "Random Forest", "Gradient Boosting"]
    raw = cv.loc[~cv["filtrado"]].groupby("modelo")["mae_min"].mean().reindex(order)
    filtered = cv.loc[cv["filtrado"]].groupby("modelo")["mae_min"].mean().reindex(order)
    filtered.loc["Mediana"] = raw.loc["Mediana"]
    fig, ax = plt.subplots(figsize=(9, 5.4))
    x = np.arange(len(order))
    ax.barh(x + 0.18, raw.to_numpy(), height=0.35, label="Sin filtrado")
    ax.barh(x - 0.18, filtered.to_numpy(), height=0.35, label="Con filtrado")
    ax.set(yticks=x, yticklabels=order, xlabel="MAE medio de validación (min)",
           title="Comparación temporal de modelos (cuatro particiones)")
    ax.invert_yaxis(); ax.legend(); ax.grid(axis="x", alpha=0.2)
    _finish(fig, out, EXPECTED[3]); trace(4, EXPECTED[3], "train; TimeSeriesSplit 4", len(train))

    # Figuras 5--8: modelo final y prueba cronologica.
    preds = _csv(root / "final_model" / "final_test_predictions.csv",
                 (TARGET, "prediccion_min", "carga"))
    if len(preds) != len(test) or set(preds["carga"].astype(str)) != set(test["carga"].astype(str)):
        raise ValueError("Las predicciones no corresponden al conjunto de prueba suministrado")
    y = pd.to_numeric(preds[TARGET], errors="raise").to_numpy(float)
    yp = pd.to_numeric(preds["prediccion_min"], errors="raise").to_numpy(float)
    if not np.isfinite(y).all() or not np.isfinite(yp).all():
        raise ValueError("Predicciones con valores no finitos")
    error = y - yp
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y, yp, s=25, alpha=0.6, label="Cargas de prueba")
    low, high = min(y.min(), yp.min()), max(y.max(), yp.max())
    ax.plot([low, high], [low, high], "--", label="Predicción perfecta")
    ax.set(xlabel="Tiempo neto observado (min)", ylabel="Tiempo neto predicho (min)",
           title="Ridge: predicción frente a observación")
    ax.grid(alpha=0.2); ax.legend()
    _finish(fig, out, EXPECTED[4]); trace(5, EXPECTED[4], "final_model/final_test_predictions.csv", len(y))

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.hist(error, bins=25, edgecolor="black", linewidth=0.5)
    ax.axvline(0, linestyle="--", label="Error cero")
    ax.set(xlabel="Residuo: observado menos predicho (min)",
           ylabel="Número de cargas", title="Distribución de errores de Ridge")
    ax.yaxis.get_major_locator().set_params(integer=True)
    ax.grid(axis="y", alpha=0.2); ax.legend()
    _finish(fig, out, EXPECTED[5]); trace(6, EXPECTED[5], "final_model/final_test_predictions.csv", len(y))

    groups = pd.cut(y, [-np.inf, 2100, 2500, np.inf], right=False,
                    labels=["Corta (<2100)", "Intermedia (2100–2499)", "Larga (≥2500)"])
    segments = pd.DataFrame({"grupo": groups, "error_absoluto_min": np.abs(error)})
    by_group = segments.groupby("grupo", observed=False)["error_absoluto_min"].agg(["mean", "count"])
    by_group.to_csv(out / "mae_intervalos_reporte.csv")
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.bar(["Corta", "Intermedia", "Larga"], by_group["mean"].values)
    ax.set(xlabel="Duración neta observada", ylabel="MAE (min)",
           title="Error de Ridge por intervalo de duración")
    ax.grid(axis="y", alpha=0.2)
    _finish(fig, out, EXPECTED[6]); trace(7, EXPECTED[6], "final_model/final_test_predictions.csv", len(y))

    model_path = root / "final_model" / "ridge_filtered.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(f"Falta el modelo ajustado: {model_path}")
    model = joblib.load(model_path)  # Solo abrir archivos .joblib generados por nosotros.
    perm = permutation_importance(
        model, prepare_features(test), test[TARGET],
        scoring="neg_mean_absolute_error", n_repeats=20, random_state=42, n_jobs=1,
    )
    importance = (pd.DataFrame({"variable": FEATURES,
                                "incremento_MAE_promedio_min": perm.importances_mean,
                                "desviacion_incremento_MAE_min": perm.importances_std})
                  .sort_values("incremento_MAE_promedio_min", ascending=True))
    importance.to_csv(out / "importancia_permutacion.csv", index=False)
    labels = {**names, "horno": "Horno", "familia_dominante": "Familia dominante"}
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh([labels[k] for k in importance["variable"]],
            importance["incremento_MAE_promedio_min"],
            xerr=importance["desviacion_incremento_MAE_min"], capsize=3)
    ax.axvline(0, linewidth=0.8, color="black")
    ax.set(xlabel="Incremento del MAE al permutar (min)",
           title="Importancia predictiva por permutación")
    ax.grid(axis="x", alpha=0.2)
    _finish(fig, out, EXPECTED[7]); trace(8, EXPECTED[7], "ridge_filtered.joblib; test", len(test))

    # Figura 9: todos los metodos comparados en el MISMO escenario K=25.
    sr = _csv(root / "scheduling_sensitivity_k25" / "sensitivity_comparison.csv",
              ("cmax_historico_min", "cmax_restringido_min", "max_reasignaciones"))
    if int(sr.iloc[0]["max_reasignaciones"]) != 25:
        raise ValueError("La figura comparativa requiere MILP con K=25")
    bars = {"Referencia": float(sr.iloc[0]["cmax_historico_min"] / 60)}
    ga = _csv(root / "scheduling_ga_k25" / "ga_summary.csv",
              ("cmax_ga_min", "max_changes"))
    if int(ga.iloc[0]["max_changes"]) != 25:
        raise ValueError("El GA no fue ejecutado con K=25")
    bars["GA, K=25"] = float(ga.iloc[0]["cmax_ga_min"] / 60)
    sa_path = root / "scheduling_sa_k25" / "sa_summary.csv"
    if sa_path.exists():
        sa = _csv(sa_path, ("cmax_sa_min", "max_changes"))
        if int(sa.iloc[0]["max_changes"]) == 25:
            bars["SA, K=25"] = float(sa.iloc[0]["cmax_sa_min"] / 60)
    bars["MILP, K=25"] = float(sr.iloc[0]["cmax_restringido_min"] / 60)
    fig, ax = plt.subplots(figsize=(8, 4.7))
    ax.bar(bars.keys(), bars.values())
    ax.set(ylabel="Makespan simulado (h)", title="Comparación de asignaciones")
    ax.tick_params(axis="x", rotation=12)
    ax.grid(axis="y", alpha=0.2)
    _finish(fig, out, EXPECTED[8]); trace(9, EXPECTED[8], "sensitivity_comparison.csv; ga_summary.csv; opcional SA", len(bars))

    # Figura 10: curva con informacion de optimalidad.
    curve = _csv(root / "scheduling_curve" / "curve_summary.csv",
                 ("K", "cmax_h", "factible", "optimo_certificado"))
    curve = curve.loc[curve["factible"].astype(bool)].sort_values("K")
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(curve["K"], curve["cmax_h"], "-", alpha=0.6)
    optimal = curve["optimo_certificado"].astype(bool)
    ax.scatter(curve.loc[optimal, "K"], curve.loc[optimal, "cmax_h"],
               label="Certificado según criterio del solver")
    if (~optimal).any():
        ax.scatter(curve.loc[~optimal, "K"], curve.loc[~optimal, "cmax_h"],
                   marker="x", s=65, label="Mejor solución hallada")
    ax.set(xlabel="Máximo de reasignaciones permitidas K (cargas)",
           ylabel="Makespan simulado (h)",
           title="Sensibilidad a la cantidad de reasignaciones")
    ax.grid(alpha=0.2); ax.legend()
    _finish(fig, out, EXPECTED[9]); trace(10, EXPECTED[9], "scheduling_curve/curve_summary.csv", len(curve))

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out / "trazabilidad_figuras.csv", index=False)
    if set(p.name for p in out.glob("*.png")) != set(EXPECTED):
        raise RuntimeError("No se generaron exactamente las diez figuras esperadas")
    return manifest_df
