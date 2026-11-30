<<<<<<< HEAD
# Optimización de cargas en hornos de recocido de acero

Proyecto académico en Python para analizar datos industriales de recocido, estudiar los factores asociados con la duración de los ciclos y comparar estrategias de **asignación de cargas completas a hornos paralelos**.

> **Alcance y advertencia:** los porcentajes de mejora de la programación se refieren a un **escenario computacional simplificado**, no a ahorros demostrados de tiempo, energía o costos en una planta. Las alternativas de horno se obtienen de evidencia histórica; **no constituyen certificados de compatibilidad metalúrgica**.

## Objetivo y alcance

1. Reconstruir cargas industriales a partir de registros de materiales y evaluar su calidad.
2. Describir relaciones entre las características de las cargas y el **tiempo neto del ciclo completo**.
3. Construir y evaluar modelos predictivos con validación cronológica.
4. Estudiar correlaciones, componentes principales (PCA), regresión múltiple y superficies de respuesta (RSM).
5. Formular un problema discreto de programación de cargas en hornos paralelos y comparar métodos de optimización.
6. Identificar requisitos adicionales para una futura aplicación industrial.

**No se optimiza todavía la receta térmica, el calentamiento individual, la microestructura del acero, la formación de nuevas cargas ni la asignación real en un calendario de planta.** La duración observada es la del ciclo neto completo, no exclusivamente la etapa de calentamiento.

## Datos y unidad de análisis

Los registros originales contienen materiales/rollos, códigos y familias de acero, identificación de carga, horno, pesos, dimensiones, parámetros registrados y duración del ciclo. Para el análisis se reconstruye una observación por `RH- Carga`, evitando contabilizar varias veces el mismo par carga–material.

| Nivel | Observaciones | Interpretación |
| --- | ---: | --- |
| Registros originales | 4,189 | Filas del archivo fuente |
| Pares carga–material distintos | 3,501 | Tras deduplicación |
| Cargas históricas únicas | 825 | Unidad para el modelado |
| Entrenamiento cronológico | 660 | Ajuste, exploración y construcción de escenarios |
| Prueba cronológica | 165 | Evaluación predictiva |
| Subconjunto inicial de optimización | 112 | Cargas de un solo código de acero |

La selección de 112 cargas facilita el **primer prototipo**; no implica que las restantes sean incorrectas ni incompatibles. Una ampliación a cargas multicíodigo exige comprobar la elegibilidad de la carga completa en cada horno, sin remezclar materiales ni inferir compatibilidad únicamente por coocurrencia histórica.

Los 26 identificadores de horno observados en el historial **no demuestran disponibilidad simultánea ni capacidades equivalentes**.

## Metodología estadística

### Correlaciones de Spearman

Correlación descriptiva en entrenamiento con `tiempo_neto_min`:

| Predictor | Coeficiente rho |
| --- | ---: |
| `peso_carga_kg` | +0.571 |
| `n_rollos` | +0.342 |
| `n_familias` | +0.068 |

Estas asociaciones **no son relaciones causales** y no bastan para predecir el efecto de cambiar una carga de horno.

### PCA

El PCA se ajusta solo con datos de entrenamiento, después de imputar y estandarizar `peso_carga_kg`, `n_rollos` y `n_familias`. El tiempo neto **no** participa en el cálculo de componentes.

| Componente | Varianza de predictores explicada |
| --- | ---: |
| PC1 | 45.24 % |
| PC2 | 34.50 % |
| PC3 | 20.26 % |
| PC1 + PC2 | 79.74 % acumulada |

PC1 se relaciona principalmente con peso y número de rollos; PC2 con diversidad de familias. La varianza explicada corresponde a los **predictores estandarizados**, no al porcentaje de variación explicada del tiempo de recocido.

Archivos generados: `results/statistics/correlation_with_target.csv`, `pca_explained_variance.csv`, `pca_component_coefficients.csv`, `spearman_heatmap.png` y `pca_projection.png`.

### Modelos predictivos, regresión y RSM

Se compararon modelos de referencia, Ridge, regresión múltiple y una RSM cuadrática, entre otras alternativas. La validación cruzada preserva el orden temporal; los umbrales de filtrado por valores atípicos se estiman exclusivamente en la porción de ajuste de cada partición.

En la evaluación final cronológica previamente obtenida, **Ridge filtrado** alcanzó aproximadamente MAE **132.12 min**, RMSE **183.48 min** y R² **0.364** en el conjunto de prueba. Es una capacidad predictiva moderada, con limitaciones para ciclos prolongados y familias poco representadas.

**Separación metodológica:** regresión y RSM modelan duración a partir de predictores; la optimización MILP/GA actual utiliza **duraciones históricas fijas por carga**, no predicciones contrafactuales de Ridge al cambiar de horno.

## Formulación de optimización

Con cargas fijas `i`, hornos candidatos `j` y tiempos `p_i` se busca minimizar el makespan `Cmax`:

```text
minimizar Cmax
sujeto a:
  sum_{j en A_i} x_ij = 1                     para cada carga i
  sum_{i: j en A_i} p_i * x_ij <= Cmax          para cada horno j
  sum_{i,j != horno_historico(i)} x_ij <= K     si se limita el cambio
  x_ij en {0,1}
```

`A_i` reúne la asignación histórica y alternativas con cobertura observada según el criterio exploratorio. En el escenario simulado se asume que:

- Todas las cargas están listas en `t = 0`.
- Un horno procesa una carga a la vez, sin interrupciones.
- `p_ij = p_i`: la duración de una carga es igual en cualquier horno candidato.
- No se modelan cambios de programa, calendarios, mantenimiento, consumo energético ni restricciones físicas certificadas.

Se minimiza **el máximo tiempo de trabajo acumulado por horno** de esta instancia, no el tiempo total observado de una campaña real con llegadas escalonadas.

### Métodos investigados y criterio de selección

| Método | Función | Ventaja | Limitación |
| --- | --- | --- | --- |
| Regresión múltiple / RSM | Modelar asociaciones y respuesta | Interpretabilidad y exploración de efectos | No resuelve directamente asignaciones discretas; no implica causalidad |
| LPT restringido a candidatos | Línea base heurística constructiva | Sencillo y rápido | Sin garantía de óptimo |
| **MILP (SciPy / HiGHS)** | **Método principal seleccionado** | Restricciones explícitas, soluciones factibles, cotas y brecha de optimalidad | Puede requerir mayor tiempo de cómputo |
| Algoritmo genético (GA) | Comparador evolutivo | Exploración estocástica de asignaciones | Depende de operadores, parámetros y semilla; sin garantía general |
| Recocido simulado / PSO / Bayesiana | Alternativas investigables | Útiles en problemas apropiados | No evaluadas aún en este mismo escenario; no se atribuyen resultados |

Se selecciona **MILP** como método principal para la asignación discreta con cargas fijas porque el problema es formulable con variables binarias, restricciones de elegibilidad y un presupuesto máximo de reasignaciones `K`. El GA permite estudiar una alternativa metaheurística, pero la primera versión todavía no iguala MILP.

### Resultados preliminares del escenario de 112 cargas

| Estrategia | Cambios respecto al horno histórico | Makespan simulado | Reducción vs. referencia |
| --- | ---: | ---: | ---: |
| Referencia histórica reconstruida | 0 | 398.15 h | 0 % |
| LPT sin límite de cambios | 98 | 216.07 h | 45.73 % |
| MILP, `K=25` | 25 | 202.97 h | 49.02 % |
| GA inicial, `K=25` | 25 | 259.70 h | 34.77 % |
| MILP sin límite, mejor solución encontrada | 95 | 181.41 h | 54.44 % |

**Comparación justa:** MILP y GA con `K=25` comparten presupuesto de cambios; el LPT anterior **no** está sujeto a ese límite. En el caso `K=25`, HiGHS reportó solución con brecha nula en la ejecución analizada; el MILP sin límite terminó con brecha distinta de cero, por lo que su solución no está certificada como óptimo global.

Se exploró además la sensibilidad para `K = 0, 5, 10, 15, 20, 25, 35, 50, 75, 112`. En los resultados reportados, la curva baja pronunciadamente hasta `K=25` y después muestra mejoras menores entre las mejores soluciones factibles; **los escenarios de K mayor no siempre alcanzaron la optimalidad**, de modo que no se puede afirmar que exista una meseta óptima certificada.

La primera ejecución del GA mostró estancamiento de la mejor solución después de cierta generación. Se requieren múltiples semillas, análisis de parámetros y otras instancias antes de extraer conclusiones generales sobre el desempeño de algoritmos genéticos.

## Aplicabilidad y limitaciones industriales

Antes de recomendar cambios en planta es necesario:

1. Verificar **capacidad de cada horno**, geometría, pesos y dimensiones admisibles.
2. Confirmar **compatibilidad metalúrgica y recetas térmicas** para la carga completa; coocurrencia histórica no equivale a autorización técnica.
3. Reconstruir **fechas de disponibilidad, inicio, fin, mantenimiento y secuencias**; los 26 hornos pueden no operar simultáneamente.
4. Estimar duraciones válidas por par carga–horno mediante validación física, operativa o predictiva apropiada, con incertidumbre.
5. Evaluar calidad final del acero, energía, costos y seguridad; ninguna mejora de makespan justifica violar especificaciones.
6. Probar nuevas reglas retrospectivamente y, con autorización, mediante un piloto supervisado.

**Conclusión provisional:** el análisis muestra margen de mejora en la **distribución simulada de cargas**, especialmente con presupuestos moderados de cambios. No demuestra una reducción equivalente del tiempo real de recocido, del consumo de energía o del costo industrial.

## Estructura del repositorio

```text
main.py
src/
  data_processing.py
  data_quality.py
  splitting.py
  eda.py
  statistical_analysis.py
  rsm_analysis.py
  modeling.py
  final_model.py
  optimization_readiness.py
  steel_compatibility_audit.py
  optimization_scenarios.py
  assignment_baseline.py
  scheduling_problem.py
  scheduling_baselines.py
  scheduling_milp.py
  scheduling_sensitivity.py
  scheduling_curve.py
  scheduling_ga.py
tests/
  test_*.py
data/                 # No distribuido
results/              # Resultados locales; no distribuido
docs/                 # Documentación técnica
requirements.txt
```

Existen otros módulos de diagnóstico y comparación en `src/` que pueden consultarse directamente.

## Ejecución

Requiere Python y las dependencias declaradas en `requirements.txt`. En Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -v
```

Ubicar el Excel autorizado en `data/raw/recocido_Tec.xlsx` (hoja `Hoja2`, encabezados en la segunda fila) y ejecutar:

```powershell
.\.venv\Scripts\python.exe main.py
```

`main.py` ejecuta una cadena de análisis, modelos y optimizaciones; algunas etapas MILP pueden consumir tiempo de cómputo. Para la curva completa, si está habilitada en la versión local:

```powershell
$env:RUN_MILP_CURVE = "1"
.\.venv\Scripts\python.exe main.py
Remove-Item Env:\RUN_MILP_CURVE
```

Para el GA, si está habilitado en `main.py`:

```powershell
$env:RUN_SCHEDULING_GA = "1"
.\.venv\Scripts\python.exe main.py
Remove-Item Env:\RUN_SCHEDULING_GA
```

Los resultados estadísticos se generan bajo `results/statistics/` y los de programación bajo `results/scheduling*/`, según la etapa. Las rutas son locales y no forman parte de la distribución pública del repositorio.

## Trabajo pendiente

- Comparación estadística del GA con **múltiples semillas** y mejora de operadores.
- Evaluación de recocido simulado bajo la misma instancia y límite `K`.
- Sensibilidad a duraciones, hornos disponibles y restricciones técnicas documentadas.
- Ampliación controlada del prototipo de 112 cargas a escenarios de mayor cobertura, preservando la partición cronológica.
- Reporte técnico final con metodología, figuras, comparación justa y discusión de aplicabilidad.

## Confidencialidad

El archivo industrial, datos derivados por carga, identificadores de materiales y exportaciones de resultados no se distribuyen aquí. Verificar `.gitignore` y `git diff --cached` antes de cada publicación. Los resultados agregados incluidos en esta documentación deben tratarse como **estimaciones de un experimento académico**, sujetos a autorización de divulgación cuando corresponda.

---
Proyecto en desarrollo. Las cifras anteriores describen ejecuciones experimentales documentadas durante el desarrollo; deben reproducirse con el mismo dataset, partición, configuración y versión de dependencias antes de la entrega técnica final.
=======
# steel-annealing-optimization-public
Programas realizados para la optimización de los procesos del acero, manteniendo confidencialidad de los datos utilizados.
>>>>>>> 6272a79854b1b6d5868bc127bb2dc08ec3096703
