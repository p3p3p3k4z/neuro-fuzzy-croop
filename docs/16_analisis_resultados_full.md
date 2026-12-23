# 16. Análisis de la Corrida Oficial `full` (389/389) y Verificación de Valores

Este documento registra el cierre de la corrida oficial `--mode full --tag full`
(5 folds × 5 semillas `[10,20,30,40,50]`, `pop=30`, `gen=50`, 30 épocas finales),
verifica que los valores reportados son correctos y recoja las observaciones
que deben acompañar al reporte técnico y al paper.

**Regla de oro:** toda cifra citada proviene de `results/final_*_full.csv|json`,
`results/final_runs_full.json` o de `paper/tables/*.tex`. Ninguna es estimada.
Los comandos de reproducción están al final (§8).

---

## 1. Resumen ejecutivo

- La corrida terminó **completa: 389 de 389 runs** (375 principales + 12 Pareto +
  1 Coverage Ablation + 1 Rule Ablation). El checkpoint quedó en
  `results/final_runs_full.json` (1.9 MB) y todos los artefactos `*_full.*`
  fueron generados, incluidas las 15 figuras de `figures/final/` y las 36
  salidas de `paper/` (11 figuras × 3 formatos + 3 tablas LaTeX).
- La **compuerta de fidelidad histórica pasó** en todos los folds auditados con
  desviación máxima `0.0000` (reconstrucción bit a bit en la misma máquina).
- Los **tests de Wilcoxon y Friedman son significativos** al 0.05 en las 8
  comparaciones registradas.
- Resultado de fondo: **GA+ANFIS es el mejor compromiso calidad/parsimonia**
  (Macro F1 Test 0.974–0.978 con 26–55 reglas activas y ~35–40 % de los
  parámetros del ANFIS sin GA), pero el **Árbol de Decisión sigue siendo el
  líder en rendimiento bruto** (Accuracy 0.9829). Ese contraste debe declararse
  con honestidad en el paper (§5.1).

---

## 2. Estado y cronología de la ejecución

| Hito | Momento | Runs |
|---|---|---|
| Inicio corrida original (`tmux nf-full`) | 20 dic | 0/389 |
| Primer corte (equipo apagado) | ~20–21 dic | 222/389 |
| Segunda escritura antes del segundo corte | 22 dic 15:17 → 18:21 | 360 → 364/389 |
| Reanudación final (`tmux nf-full`, `python -u`) | 22 dic 21:28 | 364/389 |
| Fin de los runs + `build_artifacts` | 23 dic 07:32 → 07:45 | **389/389** |

- **Tiempo de entrenamiento acumulado** (suma de `train_time_s` del checkpoint):
  **67.1 h** para los 389 runs; **60.7 h** corresponden a los 375 runs
  principales. El wall-clock real incluyó las interrupciones del equipo.
- La reanudación fue **sin pérdida**: el checkpoint guarda cada run
  (`RunCheckpoint._save` escribe tras cada `_cached`), por lo que los cortes
  solo costaron el run en vuelo, nunca los completados.
- Coste por run (media ± desviación de `train_time_s`):

| Familia | Sistema | s/run | Total (25 runs) |
|---|---|---|---|
| GA+ANFIS | A / B / C | 2243 ± 297 / 2381 ± 493 / 2608 ± 846 | 50.2 h (75 runs) |
| GA+ANN | — | 1415 ± 289 | 9.8 h |
| GA+FIS | A / B / C | 23 ± 3 / 31 ± 13 / 33 ± 10 | 0.6 h |
| ANFIS sin GA | A / B / C | 3.2 / 3.6 / 3.8 | 4.4 min |
| MLP Base | — | 2.2 | 54 s |
| FIS Puro / Decision Tree | — | ≈ 0 | < 1 s |

El GA de ANFIS (75 runs principales + 12 Pareto = 56.6 h) concentra **56.6 de
67.1 h ≈ 84 %** del coste computacional total; es el precio de la búsqueda
evolutiva y debe reportarse como tal. GA+ANN añade otras 9.8 h (14.6 %).

---

## 3. Verificación de los valores

Todas las comprobaciones se hicieron sobre los artefactos finales.

1. **Conteo de runs.** 389 = 375 principales (15 configuraciones × 5 semillas
   × 5 folds) + 12 Pareto (3 sistemas × 4 ponderaciones) + 1 Coverage +
   1 Rule Ablation. Contado en el checkpoint: coincide.
2. **Consistencia por-fold ↔ summary ↔ master.** Las medias de
   `final_kfold_results_by_fold_full.csv` reproducen exactamente
   `final_summary_mean_std_full.csv` (diferencia máxima **0.0**) y la tabla
   maestra `final_master_summary_full.csv` (columnas `Accuracy`, `Macro_F1`,
   `Reglas_Activas`, `Parametros`, `Tiempo_Inferencia_ms`, `Memoria_MB`).
3. **Spot-check desde el checkpoint.** Recalcular la media de `test_accuracy`
   directamente de `final_runs_full.json` (excluyendo Pareto) reproduce los
   valores del CSV: GA+ANFIS B 0.9762, GA+ANFIS A 0.9743, Decision Tree 0.9829,
   MLP Base 0.9480, GA+FIS B 0.8604.
4. **Auditoría de fidelidad.** `validate_fidelity` pasó en los 5 folds × 5
   semillas del Sistema B con desviación máxima `0.0000` (tolerancia 0.001 en
   los modelos deterministas). Las tolerancias por plataforma de
   `src/final_audit.py` (FIDELITY_TOLERANCES + `NFC_FIDELITY_TOL`) quedaron
   documentadas para réplicas en otros hardware.
5. **Tests estadísticos.** 7 comparaciones de Wilcoxon (pareadas por bloque
   semilla×fold, n=25) + 1 Friedman sobre 6 modelos del Sistema B; todas con
   `significant_0.05 = True` (§5).
6. **Cobertura.** En todos los runs GA+ANFIS y GA+FIS, `uncovered_classes = 0`
   tras la reparación (máximo y media = 0). La reparación de cobertura nunca
   se activó en esta corrida porque el GA ya mantenía las 22 clases cubiertas;
   el estudio de caso Coverage Ablation (§5.6) demuestra su efecto cuando sí
   hay clases descubiertas.
7. **Anti-fuga.** `assert_no_leakage` verificado en los 5 folds (Train/Val/Test
   disjuntos) durante la corrida.

---

## 4. Resultados por familia (Test, media ± desviación, n = 25)

Fuente: `final_summary_mean_std_full.csv` / `final_master_summary_full.csv`.

| Modelo | Accuracy | Macro F1 | Reglas act. | Parámetros | Inf. (ms/muestra) | Mem. (MB) |
|---|---|---|---|---|---|---|
| MLP Base | 0.9480 ± 0.0099 | 0.9475 ± 0.0099 | — | 3318 | 0.0007 | 0.015 |
| **Decision Tree** | **0.9829 ± 0.0042** | **0.9829 ± 0.0042** | 34 | 34 | 0.0005 | 0.098 |
| GA+ANN | 0.9760 ± 0.0081 | 0.9757 ± 0.0084 | — | 2216 ± 1272 | 0.0009 | 0.012 |
| FIS Puro A | 0.6966 ± 0.0105 | 0.6616 ± 0.0144 | 66 | 1494 | 0.0061 | 1.22 |
| FIS Puro B | 0.9297 ± 0.0084 | 0.9286 ± 0.0087 | 110 | 2490 | 0.0113 | 2.02 |
| FIS Puro C | 0.9504 ± 0.0125 | 0.9500 ± 0.0130 | 154 | 3486 | 0.0149 | 2.81 |
| ANFIS sin GA A | 0.9094 ± 0.0194 | 0.9081 ± 0.0202 | 66 | 11658 | 0.0034 | 0.051 |
| ANFIS sin GA B | 0.9678 ± 0.0063 | 0.9674 ± 0.0064 | 110 | 19430 | 0.0057 | 0.083 |
| ANFIS sin GA C | 0.9662 ± 0.0092 | 0.9659 ± 0.0095 | 154 | 27202 | 0.0079 | 0.116 |
| GA+FIS A | 0.6702 ± 0.0277 | 0.6305 ± 0.0320 | 33.8 ± 2.9 | 786 ± 64 | 0.0032 | 0.68 |
| GA+FIS B | 0.8604 ± 0.0325 | 0.8551 ± 0.0353 | 53.1 ± 7.8 | 1238 ± 172 | 0.0052 | 1.05 |
| GA+FIS C | 0.8693 ± 0.0279 | 0.8648 ± 0.0303 | 68.3 ± 10.7 | 1600 ± 235 | 0.0068 | 1.36 |
| GA+ANFIS A | 0.9743 ± 0.0069 | 0.9740 ± 0.0071 | 26.4 ± 1.3 | 4688 ± 233 | 0.0022 | 0.051 |
| GA+ANFIS B | 0.9762 ± 0.0063 | 0.9761 ± 0.0064 | 38.8 ± 2.4 | 6892 ± 429 | 0.0028 | 0.083 |
| GA+ANFIS C | 0.9778 ± 0.0078 | 0.9778 ± 0.0078 | 54.5 ± 3.8 | 9694 ± 672 | 0.0034 | 0.116 |

Métricas de rigor solo exactas (Sistema B, `paper/tables/tabla_M1`):
κ = 0.9264 / MCC = 0.9269 (FIS Puro B), κ = 0.9663 / MCC = 0.9663
(ANFIS sin GA B), **κ = 0.9750 / MCC = 0.9751 (GA+ANFIS B)**.

---

## 5. Observaciones y hallazgos

### 5.1 El Árbol de Decisión gana en bruto; los modelos difusos ganan en interpretabilidad
El DT (34 hojas, 34 parámetros) alcanza Accuracy/Macro F1 0.9829, por encima de
todo modelo difuso. Es un resultado **honesto y esperable** en un dataset tabular
pequeño y balanceado (2,200 filas, 100 por clase). El argumento del proyecto no
es "superar al DT en F1", sino entregar un modelo **casi tan bueno** (GA+ANFIS
B: 0.9761, −0.7 pp) que es **interpretable regla a regla** y cuyo rendimiento es
**significativamente mejor que su propia línea base** (ANFIS sin GA B). El paper
debe declarar esto explícitamente en vez de ocultarlo.

### 5.2 GA+ANFIS: el GA mejora el ANFIS y lo poda drásticamente
Frente a ANFIS sin GA (mismo sistema, mismas reglas de base):

| Comparación | Δ Macro F1 | Δ Accuracy | Poda de reglas | Parámetros resultantes |
|---|---|---|---|---|
| A | **+0.0659** | +0.0649 | 66 → 26.4 (−60.0 %) | ×0.402 |
| B | +0.0087 | +0.0084 | 110 → 38.8 (−64.8 %) | ×0.355 |
| C | +0.0119 | +0.0116 | 154 → 54.5 (−64.6 %) | ×0.356 |

Las tres mejoras son **significativas** (Wilcoxon p < 0.001). El hallazgo
central del proyecto se sostiene: la evolución no solo ajusta parámetros,
sino que **descubre qué reglas sobran**, conservando ~35 % de los parámetros
con mejor F1. La ganancia es mayor en el sistema más pequeño (A), donde el GA
repara una base de reglas débil.

### 5.3 GA+FIS: resultado negativo significativo (declararlo)
Contra FIS Puro, el GA **deteriora** el F1 de forma significativa en los tres
sistemas: ΔF1 = −0.0311 (A), −0.0735 (B), −0.0852 (C), todos con Wilcoxon
p < 0.001. Aunque poda ~49–56 % de las reglas, la Fitness (F1 + penalización
de cobertura + parsimonia) termina sacrificando precisión en un FIS de orden 0
cuyas conclusiones ya están fijadas por K-Means. **Observación:** el GA aporta
en la fase consequent (ANFIS), no en la antecedent estática (FIS puro). Esta
asimetría es en sí un hallazgo y debe reportarse como limitación del alcance
del GA sobre FIS puro.

### 5.4 GA+ANN es competitivo con menos parámetros
GA+ANN (0.9757) ≈ GA+ANFIS B (0.9761) con 2216 parámetros (vs 6892) y menor
latencia (0.0009 vs 0.0028 ms/muestra). La mejora sobre MLP Base es
significativa (ΔF1 +0.0282). Pero GA+ANN es caja negra: no produce reglas.
Es la alternativa "neuronal pura" del proyecto y sirve de control.

### 5.5 Frente de Pareto (12 configuraciones, 7 óptimas)
`final_pareto_front_full.csv`: el barrido de ponderaciones
(F1 / cobertura / parsimonia) genera un frente con 7 puntos óptimos. Destacan:
- Sistema A: 26 reglas con Test F1 0.9886 (ponderación 0.75/0.15/0.10).
- Sistema C: 44 reglas con Test F1 0.9864 (ponderación 0.50/0.35/0.15).
- Sistema B: 34 reglas con Test F1 0.9793 (ponderación 0.50/0.35/0.15).

Muestra que **más peso a la parsimonia no penaliza el F1** en este dataset:
los extremos del frente conservan ~0.98 de F1 con la mitad de reglas.

### 5.6 Cobertura: la reparación funciona cuando hace falta
El estudio de caso Coverage Ablation (máscara cruda del Avance 2 vs reparada,
Sistema B) pasa de **3 clases sin regla a 0** y sube el Macro F1 de 0.9545 a
0.9793, con tiempo de entrenamiento prácticamente idéntico (2.84 s → 2.86 s).
En la corrida `full` el GA ya mantuvo cobertura completa (0 clases descubiertas
en los 150 runs GA), de modo que la reparación quedó como red de seguridad.

### 5.7 Interpretabilidad post-hoc
- **Ablación de reglas** (leave-one-rule-out sobre GA+ANFIS A/B/C, 120 reglas):
  39 **Críticas**, 35 Moderadas, 46 Marginal/Redundantes; la regla más crítica
  cuesta ΔF1 = 0.1319 al eliminarse (`final_rule_ablation_report_full.csv`).
  Confirma que la poda del GA deja un núcleo de reglas realmente necesarias.
- **Falsas alarmas** (`final_falsas_alarmas_por_cultivo_full.csv`): FIS Puro B
  es el que más FP comete (jute FPR 1.61 %, blackgram 1.34 %); GA+ANFIS B las
  reduce (jute FPR 0.79 %) manteniendo recall alto.
- **Permutation importance** (`final_comparativa_permutation_importance_full.csv`):
  el orden de importancia es **consistente entre los 5 modelos auditados**
  (RF, GA+ANN, FIS Puro B, ANFIS sin GA B, GA+ANFIS B): humedad > lluvia >
  N ≈ P ≈ K >> temperatura ≈ pH. La explicación no depende del modelo.
- **Auditoría por cultivo**: GA+ANFIS B alcanza recall 1.000 en la mayoría de
  cultivos con ~1.6–5 reglas activas por clase (`final_auditoria_aciertos_fallas_por_cultivo_full.csv`).

### 5.8 Coste vs beneficio
GA+ANFIS cuesta ~37–43 min/run de búsqueda (≈84 % del cómputo total) a cambio de
+0.7 a +6.6 pp de F1 sobre su línea base y ~60 % menos reglas. GA+FIS cuesta
~30 s/run y no mejora. La recommendation para el paper es presentar el
presupuesto GA como inversión justificada **solo** en la familia ANFIS.

---

## 6. Inventario de artefactos generados

| Ubicación | Archivos | Contenido |
|---|---|---|
| `results/final_runs_full.json` | 1 | Checkpoint con los 389 runs + config |
| `results/final_kfold_results_by_fold_full.csv` | 1 | 375 filas por fold/semilla (métricas, tiempos, poda) |
| `results/final_summary_mean_std_full.csv` | 1 | Media ± desviación por familia/sistema |
| `results/final_master_summary_full.csv` | 1 | Tabla maestra (Accuracy, F1, reglas, parámetros, tiempo, memoria) |
| `results/final_statistical_tests_full.csv` | 1 | 7 Wilcoxon + 1 Friedman |
| `results/final_pareto_front_full.csv` | 1 | 12 configuraciones Pareto (7 óptimas) |
| `results/final_comparacion_directa_base_vs_ga_full.csv` | 1 | ΔF1/Δreglas/Δtiempo base vs GA |
| `results/final_comparativa_permutation_importance_full.csv` | 1 | Importancia por modelo (5 modelos) |
| `results/final_rule_ablation_report_full.csv` | 1 | 120 reglas con criticidad |
| `results/final_class_coverage_report_full.csv` | 1 | Cobertura por clase/run |
| `results/final_auditoria_aciertos_fallas_por_cultivo_full.csv` | 1 | TP/FN/recall por cultivo |
| `results/final_falsas_alarmas_por_cultivo_full.csv` | 1 | FPR/precision por cultivo |
| `results/final_pares_confundidos_test_full.csv` | 1 | Pares confundidos |
| `results/final_umbrales_fisicos_sin_vs_con_ga_full.csv` | 1 | Umbrales lingüísticos físicos |
| `results/final_best_chromosomes_full.json` | 1 | Cromosomas GA ganadores |
| `results/final_casos_inferencia_auditados_full.json` | 1 | Casos frontera auditados |
| `results/final_anexo_reglas_optimizadas_ABC_full.txt` | 1 | Anexo de reglas optimizadas |
| `figures/final/*_full.png` | 15 | Figuras de la entrega |
| `paper/figures/` | 33 | 8 principales + 3 rigor × (pdf, svg, png 300 dpi) |
| `paper/tables/` | 3 | M1 comparativa maestra, M2 Pareto/significancia, M3 criticidad |

---

## 7. Observaciones para el reporte y el paper

1. **Declarar el liderato del Decision Tree** (§5.1) y enfocar la contribución
   en interpretabilidad + mejora significativa sobre la línea base difusa.
2. **Reportar GA+FIS como resultado negativo** (§5.3); es información valiosa
   sobre el alcance del GA y evita una lectura selectiva de los resultados.
3. **Citar el coste computacional** (§2 y §5.8): ~67 h acumuladas, ≈84 % en el
   GA de ANFIS. Da honestidad metodológica y contexto de reproducibilidad.
4. **Usar κ/MCC solo del Sistema B** (los únicos exactos); el resto va con
   `---` como ya está en `tabla_M1`.
5. **Las figuras del paper ya están generadas** (`paper/`); el plan de
   correcciones `docs/plan_correcciones_D1_D28.md` puede cerrarse porque los
   `<PENDIENTE_FULL>` ya tienen datos reales.
6. **Réplica en otro hardware:** la compuerta de fidelidad ahora tolera
   desviaciones pequeñas de plataforma (`NFC_FIDELITY_TOL`); en una máquina
   distinta los valores de F1 pueden desviarse ~0.005 sin que eso invalide
   nada (ver `src/final_audit.py`).

---

## 8. Reproducción

```bash
# Corrida oficial (reanuda desde el checkpoint si existe)
uv run python run_final_experiments.py --mode full --tag full

# Figuras y tablas del paper a partir de los artefactos full
uv run python src/paper_figures.py --tag full

# Verificación rápida del checkpoint
uv run python -c "import json; d=json.load(open('results/final_runs_full.json')); print(len(d['runs']))"
```

Comandos de verificación usados en este documento (todos opcionales):

```bash
# consistencia por-fold vs summary
uv run python - <<'PY'
import pandas as pd
bf = pd.read_csv("results/final_kfold_results_by_fold_full.csv")
sm = pd.read_csv("results/final_summary_mean_std_full.csv")
g = bf.groupby(["family","system"])["test_macro_f1"].mean()
print(g.round(4).to_string())
PY
```