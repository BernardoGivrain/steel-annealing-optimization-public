
from pathlib import Path
from src.data_processing import load_data, build_load_dataset
from src.eda import run_eda
from src.data_quality import audit_loads
from src.splitting import temporal_train_test_split
from src.modeling import run_modeling
from src.model_diagnostics import run_training_diagnostics
from src.model_sensitivity import run_outlier_sensitivity
from src.robust_modeling import run_robust_comparison
from src.final_model import evaluate_selected_model
from src.statistical_analysis import run_statistical_analysis
from src.rsm_analysis import run_rsm_comparison
from src.optimization_readiness import run_optimization_readiness
from src.assignment_baseline import build_assignment_baseline
from src.scheduling_problem import build_scheduling_problem
from src.scheduling_milp import run_scheduling_milp
from src.scheduling_ga import run_scheduling_ga
import os
import pandas as pd
from src.steel_compatibility_audit import audit_steel_compatibility
from src.optimization_scenarios import build_observed_furnace_options
from src.scheduling_baselines import run_scheduling_baselines
from src.scheduling_sensitivity import run_scheduling_sensitivity
from src.scheduling_curve import (
    run_scheduling_curve,
    DEFAULT_K_VALUES,
)
from src.scheduling_benchmark import run_scheduling_benchmark
from src.predictive_report import run_predictive_report
from src.predictive_error_analysis import run_predictive_error_analysis
from src.report_figures import run_report_figures

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "raw" / "recocido_Tec.xlsx"


def  main():

    df = load_data(DATA_PATH)

    raw_df = df.copy()


    print("Steel Annealing Optimization")
    print("-" * 40)
    print(f"Rows: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    print(f"Unique loads: {df['RH- Carga'].nunique()}")

    print("\nFirst five rows:")
    print(df.head())

    loads = build_load_dataset(df)

    print("\nLoad-level dataset:")
    print(loads.shape)
    print(loads.head())

    print("\nData quality:")
    print("Loads:", len(loads))
    print("Missing temperatures:", loads["temp_sat_C"].isna().sum())
    print("Inconsistent weights:", (~loads["peso_consistente"]).sum())

    output_path = BASE_DIR / "data" / "processed" / "cargas_depuradas.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    loads.to_csv(output_path, index=False)

    print(f"\nProcessed dataset saved to: {output_path}")


    # Exploratory Data Analysis
    eda_dir = BASE_DIR / "results" / "eda"

    print("\nStarting exploratory data analysis...")

    report = run_eda(loads, eda_dir)

    print("\nEDA completed successfully!")
    print("Loads analyzed:", report["n_loads"])
    print("Furnaces:", report["n_furnaces"])
    print("Results saved to:", eda_dir)

    audit = audit_loads(
        loads,
        BASE_DIR / "results" / "quality",
    )

    print("\nQuality audit")
    print("Loads requiring review:", audit["requiere_revision"].sum())


    # Chronological train-test split
    train, test = temporal_train_test_split(
        loads,
        train_fraction=0.80,
    )

    processed_dir = BASE_DIR / "data" / "processed"

    train.to_csv(
        processed_dir / "train.csv",
        index=False,
    )

    test.to_csv(
        processed_dir / "test.csv",
        index=False,
    )

    print("\nChronological data split")
    print("-" * 40)

    print("Training loads:", len(train))
    print("Testing loads:", len(test))

    print(
        "Training period:",
        train["fecha_produccion"].min(),
        "to",
        train["fecha_produccion"].max(),
    )

    print(
        "Testing period:",
        test["fecha_produccion"].min(),
        "to",
        test["fecha_produccion"].max(),
    )

    modeling_dir = BASE_DIR / "results" / "modeling"

    report = run_modeling(
        train,
        test,
        modeling_dir,
    )

    print("\nTemporal cross-validation results:")
    print(report["cv"].to_string(index=False))

    print("\nSelected model:", report["winner"])

    print("\nFinal test results:")
    print(report["test"].to_string(index=False))

    diagnostics_dir = BASE_DIR / "results" / "diagnostics"

    diagnostics = run_training_diagnostics(
        train,
        diagnostics_dir,
    )

    print("\nTraining diagnostics")
    print("-" * 40)

    print(
        "Training outliers:",
        diagnostics["n_outliers"],
    )

    print(
        "Upper outlier threshold:",
        round(diagnostics["upper_threshold"], 2),
    )

    print("\nMonthly summary:")
    print(diagnostics["monthly"].to_string(index=False))

    print("\nValidation errors by fold:")
    print(diagnostics["folds"].to_string(index=False))

    sensitivity = run_outlier_sensitivity(
        train,
        BASE_DIR / "results" / "sensitivity",
    )

    print("\nOutlier sensitivity analysis:")
    print(sensitivity.to_string(index=False))

    robust_results = run_robust_comparison(
        train,
        BASE_DIR / "results" / "robust",
    )

    print("\nRobust regression comparison:")
    print(robust_results.to_string(index=False))

    final_report = evaluate_selected_model(
        train,
        test,
        BASE_DIR / "results" / "final_model",
    )

    print("\nSelected model evaluation")
    print("Training loads:", final_report["n_training"])
    print("Loads used for fitting:", final_report["n_filtered"])
    print("Test loads:", final_report["n_test"])

    print("\nFinal metrics:")
    print(final_report["metrics"].to_string(index=False))

    statistical_dir = BASE_DIR / "results" / "statistics"

    statistical_report = run_statistical_analysis(
        train,
        statistical_dir,
    )

    print("\n=== ANALISIS ESTADISTICO ===")

    print("\nCorrelaciones con el tiempo neto:")
    print(
        statistical_report[
            "correlation_with_target"
        ].to_string(index=False)
    )

    print("\nVarianza explicada por PCA:")
    print(
        statistical_report[
            "explained_variance"
        ].to_string(index=False)
    )

    print("\nCoeficientes de componentes principales:")
    print(
        statistical_report[
            "component_coefficients"
        ].to_string()
    )

    rsm_report = run_rsm_comparison(
        train,
        BASE_DIR / "results" / "rsm",
    )

    print("\n=== REGRESION MULTIPLE Y RSM ===")

    print("\nComparacion de modelos:")
    print(
        rsm_report["summary"].to_string(index=False)
    )

    print("\nCargas utilizadas para ajustar RSM:")
    print(rsm_report["n_rsm_training"])

    optimization_report = run_optimization_readiness(
        train,
        BASE_DIR / "results" / "optimization",
    )

    print("\n=== AUDITORIA DE OPTIMIZACION ===")

    print("\nVariables candidatas:")
    print(
        optimization_report["inventory"].to_string(
            index=False
        )
    )

    print("\nResumen por horno:")
    print(
        optimization_report["furnace"].to_string(
            index=False
        )
    )

    print("\nCobertura por familia y horno:")
    print(
        optimization_report["coverage"].to_string(
            index=False
        )
    )

    compatibility_report = audit_steel_compatibility(
        df,
        train,
        BASE_DIR / "results" / "compatibility",
    )

    print("\n=== AUDITORIA DE ACEROS ===")

    print("\nEstados de las cargas:")
    print(
        compatibility_report["composition"][
            "estado_auditoria"
        ].value_counts()
    )

    print("\nCombinaciones historicas de aceros:")
    print(
        compatibility_report["cooccurrence"]
        .head(15)
        .to_string(index=False)
    )

    print("\nCobertura por acero y horno:")
    print(
        compatibility_report["coverage"]
        .head(15)
        .to_string(index=False)
    )

    scenario_report = build_observed_furnace_options(
        train=train,
        composition=compatibility_report["composition"],
        coverage=compatibility_report["coverage"],
        output_dir=BASE_DIR / "results" / "scenarios",
        min_support=10,
    )

    print("\n=== ESCENARIOS DE ASIGNACION ===")

    print("\nResumen de alternativas:")
    print(
        scenario_report["summary"].to_string(
            index=False
        )
    )

    print("\nCargas con dos o mas hornos observados:")
    print(
        scenario_report["summary"][
            "tiene_alternativas"
        ].sum()
    )

    assignment_report = build_assignment_baseline(
        options=scenario_report["options"],
        summary=scenario_report["summary"],
        output_dir=BASE_DIR / "results" / "assignment",
    )

    print("\n=== ESCENARIO BASE DE ASIGNACIÓN ===")

    print("\nTipos de opciones:")
    print(
        assignment_report["candidates"][
            "tipo_opcion"
        ].value_counts()
    )

    print("\nCargas con alternativas:")
    print(
        assignment_report["summary"][
            "tiene_alternativas"
        ].sum()
    )

    scheduling_report = build_scheduling_problem(
        train=train,
        candidates=assignment_report["candidates"],
        output_dir=BASE_DIR / "results" / "scheduling",
        scenario="exploratory",
    )

    print("\n=== PROBLEMA DE OPTIMIZACION ===")

    print("\nResumen de la instancia:")
    print(
        scheduling_report["summary"].to_string(
            index=False
        )
    )

    print("\nCarga de trabajo por horno:")
    print(
        scheduling_report[
            "historical_workload"
        ].to_string(index=False)
    )

    baseline_report = run_scheduling_baselines(
        loads=scheduling_report["loads"],
        options=scheduling_report["options"],
        output_dir=BASE_DIR / "results" / "scheduling_baselines",
    )

    print("\n=== COMPARACION DE ASIGNACIONES ===")
    print(
        baseline_report["summary"].to_string(
            index=False
        )
    )

    print("\nCarga de trabajo por horno:")
    print(
        baseline_report["workloads"].to_string(
            index=False
        )
    )

        # Optimización exacta del escenario exploratorio.
    milp_report = run_scheduling_milp(
        loads=scheduling_report["loads"],
        options=scheduling_report["options"],
        output_dir=BASE_DIR / "results" / "scheduling_milp",
        max_changes=None,
        time_limit=120.0,
        mip_rel_gap=0.001,
    )

    print("\n=== OPTIMIZACION MILP ===")

    print("\nResumen de solución:")
    print(
        milp_report["summary"].to_string(
            index=False
        )
    )

    print("\nDistribución de trabajo:")
    print(
        milp_report["workloads"].to_string(
            index=False
        )
    )

    print("\n=== COMPARACION LPT VS MILP ===")

    lpt_cmax = float(
        baseline_report["summary"][
            "cmax_lpt_min"
        ].iloc[0]
    )

    milp_cmax = float(
        milp_report["summary"][
            "cmax_milp_min"
        ].iloc[0]
    )

    print(f"LPT: {lpt_cmax:.2f} min")
    print(f"MILP: {milp_cmax:.2f} min")

    print(
        "Diferencia relativa respecto a LPT: "
        f"{100 * (lpt_cmax - milp_cmax) / lpt_cmax:.2f}%"
    )

        # Sensibilidad MILP: máximo 25 reasignaciones.
    sensitivity_report = run_scheduling_sensitivity(
        loads=scheduling_report["loads"],
        options=scheduling_report["options"],
        output_dir=(
            BASE_DIR / "results" / "scheduling_sensitivity_k25"
        ),
        max_changes=25,
        time_limit=120.0,
        mip_rel_gap=0.001,
    )

    print("\n=== SENSIBILIDAD MILP: K = 25 ===")

    print("\nResumen:")
    print(
        sensitivity_report["summary"].to_string(
            index=False
        )
    )

    print("\nReasignaciones realizadas:")
    print(
        sensitivity_report["assignments"][
            "reasignada"
        ].sum()
    )

    print("\nCargas de trabajo por horno:")
    print(
        sensitivity_report["workloads"].to_string(
            index=False
        )
    )

    # Curva de sensibilidad MILP.
    # Solo se ejecuta si RUN_MILP_CURVE=1.
    if os.environ.get("RUN_MILP_CURVE") == "1":

        print("\n=== CURVA DE SENSIBILIDAD MILP ===")

        curve_report = run_scheduling_curve(
            loads=scheduling_report["loads"],
            options=scheduling_report["options"],
            output_dir=(
                BASE_DIR / "results" / "scheduling_curve"
            ),
            k_values=DEFAULT_K_VALUES,
            time_limit=120.0,
            mip_rel_gap=0.001,
        )

        print("\nResultados por escenario:")
        print(
            curve_report["summary"][
                [
                    "K",
                    "factible",
                    "optimo_certificado",
                    "n_reasignaciones",
                    "cmax_min",
                    "reduccion_simulada_pct",
                    "brecha_relativa_solver",
                ]
            ].to_string(index=False)
        )
            # Ejecutar algoritmo genetico bajo demanda.
    if os.environ.get("RUN_SCHEDULING_GA") == "1":

        print("\n=== ALGORITMO GENETICO: K = 25 ===")

        ga_report = run_scheduling_ga(
            loads=scheduling_report["loads"],
            options=scheduling_report["options"],
            output_dir=(
                BASE_DIR / "results" / "scheduling_ga_k25"
            ),
            max_changes=25,
            population_size=80,
            generations=250,
            crossover_rate=0.85,
            mutation_rate=0.08,
            elite_count=4,
            tournament_size=3,
            seed=42,
        )

        print("\nResumen del algoritmo genetico:")
        print(
            ga_report["summary"].to_string(
                index=False
            )
        )

        print("\nCarga de trabajo por horno:")
        print(
            ga_report["workloads"].to_string(
                index=False
            )
        )

        # Comparar con nuestro MILP K=25.
        milp_reference = (
            BASE_DIR
            / "results"
            / "scheduling_sensitivity_k25"
            / "sensitivity_comparison.csv"
        )

        if milp_reference.exists():
            reference = pd.read_csv(milp_reference)

            milp_cmax = float(
                reference["cmax_restringido_min"].iloc[0]
            )

            ga_cmax = float(
                ga_report["summary"][
                    "cmax_ga_min"
                ].iloc[0]
            )

            print("\nComparacion con MILP K=25:")
            print(f"MILP: {milp_cmax:.2f} min")
            print(f"GA:   {ga_cmax:.2f} min")

            print(
                "Diferencia respecto a MILP: "
                f"{100 * (ga_cmax - milp_cmax) / milp_cmax:.2f}%"
            )
    

    if os.environ.get("RUN_SCHEDULING_BENCHMARK") == "1":

        print("\n=== BENCHMARKING GA VS SA ===")

        n_runs = int(
            os.environ.get("BENCHMARK_RUNS", "30")
        )

        benchmark_report = run_scheduling_benchmark(
            loads=scheduling_report["loads"],
            options=scheduling_report["options"],
            milp_report=sensitivity_report["solver"],
            output_dir=(
                BASE_DIR
                / "results"
                / "scheduling_benchmark_k25"
            ),
            seeds=range(n_runs),
            max_changes=25,
        )

        print("\n=== RESULTADOS INDIVIDUALES ===")
        print(
            benchmark_report["runs"].to_string(
                index=False
            )
        )

        print("\n=== RESUMEN ESTADISTICO ===")
        print(
            benchmark_report["summary"].to_string(
                index=False
            )
        )

        print(
            "\nReferencia MILP (min):",
            benchmark_report["milp_cmax_min"],
        )
    
    # Resultados predictivos para el reporte.
    predictive_report = run_predictive_report(
        train=train,
        test=test,
        model_path=(
            BASE_DIR
            / "results"
            / "final_model"
            / "ridge_filtered.joblib"
        ),
        output_dir=(
            BASE_DIR
            / "results"
            / "predictive_report"
        ),
    )

    print("\n=== REPORTE PREDICTIVO ===")

    print("\nMetricas:")
    print(
        predictive_report["metrics"].to_string(
            index=False
        )
    )

    print("\nImportancia de variables:")
    print(
        predictive_report["importance"].to_string(
            index=False
        )
    )

    print("\nResumen de datos:")
    print(
        predictive_report["data_summary"].to_string(
            index=False
        )
    )


    # Diagnostico de residuos del modelo predictivo.
    if os.environ.get("RUN_PREDICTIVE_ERRORS") == "1":

        print("\n=== ANALISIS DE ERRORES PREDICTIVOS ===")

        prediction_path = (
            BASE_DIR
            / "results"
            / "final_model"
            / "final_test_predictions.csv"
        )

        predictions = pd.read_csv(
            prediction_path,
            dtype={"carga": "string"},
        )

        error_report = run_predictive_error_analysis(
            predictions=predictions,
            output_dir=(
                BASE_DIR
                / "results"
                / "predictive_errors"
            ),
        )

        print("\nResumen general:")
        print(
            error_report["summary"].to_string(
                index=False
            )
        )

        print("\nErrores por intervalo:")
        print(
            error_report["segments"].to_string(
                index=False
            )
        )
    
    if os.environ.get("RUN_REPORT_FIGURES") == "1":

        print("\n=== GENERACIÓN DE FIGURAS ===")

        figures_report = run_report_figures(
            loads=loads,
            train=train,
            test=test,
            results_dir=BASE_DIR / "results",
            output_dir=BASE_DIR / "figuras",
        )

        print("\nFiguras generadas:")
        print(
            figures_report.to_string(index=False)
        )

        print(
            "\nFiguras disponibles en:",
            BASE_DIR / "figuras",
        )    

if __name__ == "__main__":
    main()
