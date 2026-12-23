# Plan de revisión COMIA 2027 — de 6.8/10 a ≥8.5/10

**Fecha del plan:** 2026-12-23  
**Repositorio:** `/home/m4r10/Documents/projects/neuro-fuzzy-croop`  
**Envío COMIA 2027:** 17 de enero de 2027; notificación 28 de febrero; cámara-lista 14 de marzo; congreso 19–23 de abril, Guadalajara.  
**Estado:** propuesta de ejecución; **no se ha implementado ningún cambio de código, figuras, `.tex`, `.bib` ni `articulo.md`**. Este documento es el único archivo nuevo de la tarea de planificación.  
**Regla de trabajo:** ningún `git push`; los commits sólo se harán localmente y con autorización expresa. No relanzar `--mode full` sin aprobar la ruta de la Fase 1.

---

## 1. Resumen ejecutivo y metas

El artículo obtuvo **6.8/10 (*Borderline / Revisiones mayores*)** con una corrida `full` que, según el diagnóstico base, aún estaba en ejecución. La auditoría de solo lectura cambia un dato crítico: **la corrida `full` ya terminó completo con 389/389 runs** y sus artefactos están en `results/`, `paper/` y `docs/16_analisis_resultados_full.md`. El manuscrito `Articulo/` sigue, sin embargo, congelado en la versión antigua `standard` (una semilla, 5 folds), con marcadores `<PENDIENTE_FULL>`, tabla M1 de 7 columnas y tres figuras.

El plan persigue un **≥8.5/10** cerrando tres bloques:

1. **Científico-estadístico (P1):** integrar la corrida `full` (25 bloques fold×semilla), incorporar **Random Forest como modelo 16 en K-Fold**, completar **κ y MCC** de los 16 modelos, y reescribir Resumen/Sección 4/Sección 5 con las cifras reales.
2. **Rigor metodológico y reproducibilidad (P1–P2):** auditar el orden TSK (FIS puro orden 0 vs. ANFIS orden 1) y la fórmula de parámetros, corregir la **Eq. (1)** para que coincida con el código real, documentar hiperparámetros/semillas/entorno, y reparar la anonimización de doble ciego.
3. **Presentación y evidencia (P1–P3):** integrar `fig08` de permutación, renovar figuras/tablas desde `full`, ampliar la bibliografía de 9 a **17–18 referencias verificadas**, corregir erratas y cerrar en **12/12 páginas LLNCS, 0 errores, 0 overfull**.

La única brecha que impide cerrar el bloque científico sin una corrida larga es que **Random Forest y κ/MCC de los 12 modelos no auditados no están en los artefactos `full` actuales**. El plan propone una **Fase 1 rayos-X/ligera** (reconstrucción de modelos finales desde los cromosomas ya guardados + RF en K-Fold, ~0.5–1.5 h de CPU) en lugar de repetir las ~67 h de `full`; la alternativa de re-ejecución completa queda como decisión del usuario.

---

## 2. Reconciliación del diagnóstico base con la auditoría real

| Punto del diagnóstico 6.8/10 | Verificación real en el repositorio | Implicación para el plan |
|---|---|---|
| “Falta corrida `full` / está en ejecución” | **Terminada: 389/389 runs** (375 principales + 12 Pareto + 1 Coverage Ablation + 1 Rule Ablation), 67.1 h acumuladas; documentada en `docs/16_analisis_resultados_full.md`; `results/final_runs_full.json` contiene 389 runs y `final_runs_final_standard.json` es la versión vieja de 89 runs. | La migración de cifras `full` es inmediata; ya no hay que esperar una corrida de 67 h para el manuscrito. |
| “Random Forest ausente del K-Fold (16 vs. 15 modelos)” | **Confirmado**: `final_master_summary_full.csv` y `paper/tables/tabla_M1*` listan 15 modelos sin RF; `src/final_experiments.py` no entrena RF en el bucle principal. RF sí existe en `src/final_audit.py` (300 árboles, `random_state=seed`) y en la auditoría post-hoc de permutation importance (25 bloques `fold×seed`), y aparece en la partición fija antigua con 0.9977. | Hay que añadir RF al protocolo K-Fold (25 bloques) y llevarlo a M1 y, si se decide, a las pruebas estadísticas. Su coste es bajo; no justifica repetir el GA. |
| “Métricas prometidas ausentes: κ, MCC, parsimonia, memoria, tiempo” | En `paper/tables/tabla_M1*` (`full`) **sí** están parsimonia (`F1/100 params.`, `F1/regla`), inferencia (ms/muestra), memoria (MB), reglas y parámetros para los 15 modelos. **κ y MCC sólo aparecen para 3 modelos B auditados** (FIS Puro B 0.9264/0.9269; ANFIS sin GA B 0.9663/0.9663; GA+ANFIS B 0.9750/0.9751); los otros 12 tienen `---`. El CSV de falsas alarmas sólo cubre esos 3 modelos B. | Parsimonia/tiempo/memoria se integran al migrar M1. Para κ/MCC de los 16 modelos hay que recalcular matrices de confusión por fold; no se derivan de los CSV agregados actuales. |
| “Auditoría TSK orden 0 vs. orden 1/parámetros” | `PureSugenoFIS` es **orden 0** (consecuente constante por clase; 22 consecuentes por regla). `ANFISNetwork` usa **`order=1`** por defecto y en todos los llamados de `final_experiments.py` (consecuentes lineales por clase: `22×(7+1)=176` parámetros por regla activa). El texto de Metodología sólo dice “Sugeno de orden 0” para el FIS puro y no declara el orden 1 del ANFIS ni explica la fórmula de parámetros. | Reescribir Metodología con fórmula de parámetros por familia y órdenes explícitos; verificar que las cifras de M1 (1 494 / 2 490 / 3 486; 11 658 / 19 430 / 27 202; GA+ANFIS B 6 892) cuadran. |
| “Eq. (1) incorrecta” | La Eq. (1) del `.tex` usa `w_3(1-(TP-TP_min)/(TP_max-TP_min))` y sólo `-100 P_invál`. El código real (`run_ga_anfis`/`run_ga_fis` y `ga_optimizer`) usa `w_3(1-TP_act/TP_total)`, añade **`-λ_cov·N_uncovered`** con `λ_cov=5.0` y `P_invál` como conteo de violaciones; además `GA+FIS` devuelve `-100` si no hay reglas activas. | Corregir Eq. (1) y definir todos los símbolos (`w`, `λ_cov`, `P_invál`, `N_uncovered`); alinear el texto de reparaciones. |
| “Anonimización doble ciego” | `portada.tex` contiene `\author{Nombre Apellido~A. ...}` y `\institute{Universidad Tecnológica de la Mixteca...}`; `articulo.tex` incluye agradecimientos con placeholder de proyecto y comentarios con nombres del equipo/director. El PDF no declara Author, pero el contenido identificable sigue en fuente y créditos. | Versión de envío con autor anónimo, sin instituto, sin agradecimientos identificables y sin nombres en comentarios/metadatos; conservar una portada cámara-lista separada. |
| “`fig08` de permutación ausente” | `paper/figures/fig08_permutation_importance.{pdf,svg,png}` existe (generada 23-dic con `full`), pero `Articulo/src` sólo referencia fig01, fig02 y fig05. Las figuras de `Articulo/figures` y `paper/figures` tienen hashes distintos (las de `Articulo` son del 20-dic). | Sincronizar figuras `full` y añadir fig08; el CSV tiene 5 modelos (`Random Forest`, `GA+ANN`, `FIS Puro B`, `ANFIS sin GA B`, `GA+ANFIS B`) y 25 bloques; el mensaje de la figura debe citarse con ese alcance. |
| “Reescribir Sección 5.1 / Resumen” | Ambos siguen en `standard`: Resumen dice 0.9625 y 59.82 %; Sección 5.1 afirma que RF 0.9977 en partición fija no es comparable y que el sistema C se sobreajusta; Sección 4 también conserva cifras `standard` (0.9812, 0.9809, etc.). En `full` los valores son otros: DT 0.9829 ± 0.0042; GA+ANFIS C 0.9778 ± 0.0076; B 0.9761 ± 0.0063; A 0.9740 ± 0.0070; GA+ANN 0.9757 ± 0.0082; MLP 0.9475 ± 0.0099. | Reescribir Resumen, Sección 4, 5.1 y Conclusiones con `full`; retirar la hipótesis de sobreajuste no contrastada y reportar el liderazgo bruto del DT con honestidad. |
| “Reproducibilidad / hiperparámetros” | El texto no documenta los presupuestos `full` (pop/gen/epochs por familia), semillas 10–50, 25 bloques, `seed` de partición 42, referencias fijas de Pareto/ablación, ni tiempo total; `pyproject.toml` fija `torch>=2.5`, `pygad>=3.3.1`, `scikit-learn>=1.5`, `numpy>=2`, `scipy>=1.14`. | Añadir un párrafo/tabla compacta de reproducibilidad y coste computacional (67.1 h CPU; ~84 % en GA de ANFIS; 60.7 h en 375 runs principales). |
| “Erratas y bibliografía 9 → 16–20” | `referencias.bib` tiene 9 entradas; hay erratas como “agronomo” sin tilde en Sección 5, `p = 0` mostrado como cero literal, espaciados de `\%`, y cifras/texto desincronizados. | Pasada de corrección tipográfica/ortográfica y ampliación a 17–18 referencias verificadas con DOI/Crossref. |

---

## 3. Hallazgos reales de auditoría (evidencia)

**H1 — Estado de la corrida `full`.** `results/final_runs_full.json` contiene 389 runs y `config.seeds=[10,20,30,40,50]`; `results/final_kfold_results_by_fold_full.csv` tiene 375 filas y 50 columnas; `final_summary_mean_std_full.csv` y `final_master_summary_full.csv` tienen 15 modelos × 25 runs; `docs/16_analisis_resultados_full.md` reporta 67.1 h totales y 60.7 h en los 375 runs principales.

**H2 — El manuscrito está en `standard`.** `Articulo/articulo.pdf` tiene 12 páginas y compila sin errores, pero `portada.tex` contiene `<PENDIENTE_FULL>` lógico en cifras, `seccion3_metodologia.tex` habla de corrida `full` “en ejecución”, `seccion4_resultados.tex` usa valores `standard`, y `Articulo/src/tablas/tabla_M1_comparativa_maestra.tex` es la tabla antigua de 7 columnas con $n=5$.

**H3 — M1 `full` generada fuera del manuscrito.** `paper/tables/tabla_M1_comparativa_maestra.tex` tiene 15 modelos, $n=25$, 12 columnas y notas que explican que κ/MCC sólo están disponibles para los 3 modelos B auditados; `paper/tables/` también contiene M2 (Pareto + Friedman/Wilcoxon) y M3 (criticidad de reglas). Nada de esto está incorporado todavía en `Articulo/`.

**H4 — Random Forest en K-Fold.** El bucle principal de `src/final_experiments.py` entrena MLP Base, Decision Tree, GA+ANN, FIS A/B/C, ANFIS sin GA A/B/C, GA+FIS A/B/C y GA+ANFIS A/B/C (15). RF sólo se reconstruye en `src/final_audit.py`/auditoría post-hoc (`RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1)`) para permutation importance sobre 25 bloques; no se guardan sus métricas de Test ni su fila en M1.

**H5 — κ/MCC incompletos.** `paper/tables/tabla_M1*` y `docs/16` muestran κ/MCC exclusivamente para FIS Puro B, ANFIS sin GA B y GA+ANFIS B. `results/final_falsas_alarmas_por_cultivo_full.csv` y `final_auditoria_aciertos_fallas_por_cultivo_full.csv` sólo contienen esos 3 modelos; los 12 restantes no tienen TP/FN/FP completos que permitan derivar κ/MCC sin recalcular predicciones.

**H6 — Cromosomas y parámetros disponibles para reconstrucción.** El checkpoint `full` guarda `best_centers`, `best_sigmas` y `best_mask` para los 25 bloques de GA+ANFIS A/B/C y GA+FIS A/B/C, y guarda los hiperparámetros de GA+ANN (`base_ann`/ANN) por bloque; también hay 12 runs Pareto con cromosomas. Esto permite una re-evaluación dirigida de métricas sin rehacer la búsqueda genética de ~60 h. La reconstrucción debe pasar una compuerta de fidelidad contra `final_kfold_results_by_fold_full.csv` (F1/Accuracy) antes de aceptar κ/MCC nuevos.

**H7 — Orden TSK y conteo de parámetros.** FIS puro: consecuente constante por clase (orden 0), parámetros `14K + 22R` (`14K = 7 variables × K términos × (c + σ)`), p. ej. B: `70 + 110×22 = 2 490`. ANFIS: orden 1, consecuente lineal por clase con `(7+1)` coeficientes, parámetros `14K + R_act×22×8` (B: `70 + 110×176 = 19 430`; GA+ANFIS B: `70 + 38.76×176 ≈ 6 892`). La fórmula y el orden no están en el manuscrito actual; sólo se menciona “Sugeno de orden 0” para el FIS.

**H8 — Eq. (1) no reproduce el código.** El fitness real de `GA+ANFIS` (`run_ga_anfis` en `src/final_experiments.py`) y de `GA+FIS` es:

`fitness = w1·F1_val + w2·(1 − R_act/R_tot) + w3·(1 − TP_act/TP_total) − λ_cov·N_uncovered − 100·P_invál`

con `DEFAULT_WEIGHTS = (0.75, 0.15, 0.10)`, `DEFAULT_LAMBDA_COV = 5.0`, `P_invál` acumulando violaciones estructurales (NaN/inf, centros no estrictamente monótonos, cero reglas activas). La Eq. (1) actual sustituye el tercer término por una normalización min–max inexistente en el código y omite la penalización por cobertura.

**H9 — Figuras y estilos.** `paper/figures/` tiene 11 figuras (8 principales + 3 de rigor) en PDF/SVG/PNG 300 dpi; `Articulo/figures/` tiene los mismos nombres pero hashes distintos (versión del 20-dic). `fig08_permutation_importance` no está referenciada en el `.tex`. `fig01`, `fig02` y `fig05` sí están referenciadas y sus captions aún usan cifras `standard`.

**H10 — Pruebas estadísticas.** En `full`: Friedman global $\chi^2=109.016$ con $n=25$ bloques y $p$ que el CSV muestra como `0.0` (debe reportarse como $p<10^{-300}$ o valor mínimo representable, no “p=0”); 7 Wilcoxon pareados con $n=25$, todos significativos, $p\le 7.33\times10^{-4}$ (el CSV muestra `0.0` en varios por underflow). El texto actual reporta Friedman `3.83e-4` y Wilcoxon no significativos con 5 bloques, datos `standard`.

**H11 — Anonimización.** `Articulo/src/portada/portada.tex` tiene autores placeholder institucionales y `\institute{Universidad Tecnológica de la Mixteca...}`; los comentarios del mismo archivo listan nombres reales del equipo y del director; `Articulo/articulo.tex` incluye `\begin{credits}` con agradecimiento a la UTM y placeholder de número de proyecto. Para revisión doble ciego COMIA/CMT (doble ciego), esto debe separarse de la versión cámara-lista.

**H12 — Bibliografía.** `Articulo/referencias.bib` tiene 9 entradas (`jang1993anfis`, `gad2024pygad`, `zadeh1965fuzzy`, `takagi1985fuzzy`, `lundberg2017shap`, `fernandez2019xai`, `cropdataset`, `anfis_svm_po`, `fuzzy_crop_2020`). Faltan fuentes primarias de RF, Adam, κ, MCC, Friedman, Wilcoxon y del stack scikit-learn/PyTorch, además de erratas de edición.

**H13 — Estado git y artefactos.** `README.md` y `results/final_runs_full.json` están modificados; `Articulo/`, `paper/`, `docs/16_analisis_resultados_full.md`, `src/paper_figures_iris.py`, `figures/final/*_full.png`, `figures/por_cultivo_full/` y múltiples `results/*_full.*` están sin trackear. No se ha hecho commit y no debe hacerse `push`; `results/final_runs_full.json` es el checkpoint oficial y no debe alterarse durante la revisión.

**H14 — Presupuesto de páginas.** El PDF actual ocupa exactamente 12 páginas con 9 referencias y 3 figuras. Añadir `fig08`, ampliar referencias a 17–18 y pasar M1 a 12 columnas/16 filas incrementará la extensión; se requiere presupuesto de páginas y recortes explícitos (§6) para mantener el límite duro de 12.

---

## 4. Matriz de trazabilidad

Leyenda de prioridades: **P1** = bloqueante para ≥8.5/10 (revisor lo vería como debilidad mayor); **P2** = importante para rigor/presentación; **P3** = cierre/limpieza y trazabilidad. La columna “Archivos” indica lo que se tocaría **sólo después de aprobar el plan**.

| ID | Prioridad | Hallazgo | Causa raíz | Acción | Archivos | Criterio de validación |
|---|---|---|---|---|---|---|
| P1-01 | P1 | Manuscrito sigue en `standard` aunque `full` terminó (389/389) | Migración pendiente tras completar la corrida | Sustituir cifras, tablas, figuras y afirmaciones `standard` por `full` en todo el manuscrito; eliminar `<PENDIENTE_FULL>` y la frase “corrida full en ejecución” | `Articulo/src/portada/portada.tex`, `Articulo/src/secciones/*.tex`, `Articulo/src/tablas/*.tex`, `Articulo/figures/*` | `pdftotext` sin `PENDIENTE_FULL`; todas las cifras se rastrean a `results/final_*_full.csv`; M1 con $n=25$; PDF ≤12 páginas |
| P1-02 | P1 | RF no está en K-Fold; tabla con 15 modelos | RF sólo se reconstruye en auditoría post-hoc/fixed split; no está en el bucle principal | Añadir RF (300 árboles, `random_state=seed`, `MinMaxScaler` ajustado en Train del fold) a los 25 bloques `fold×seed`; producir fila RF en M1 y métricas por run | `src/metrics_supplement.py` (nuevo), `src/final_experiments.py` (integración futura), `paper/tables/tabla_M1*`, `results/final_rf_kfold_full.csv` | 25 runs RF con Accuracy/F1/κ/MCC/tiempo/memoria; 16 filas en M1; sin fuga (scaler solo Train); RF reproducido con semilla fija; diferencia de protocolo con 0.9977 antiguo explicada |
| P1-03 | P1 | κ/MCC ausentes para 12 de 15 modelos | Los agregados de auditoría sólo cubren 3 sistemas B; no se guardan predicciones/matrices por fold en el run principal | Implementar reconstrucción ligera desde checkpoint `full` (cromosomas/hiperparámetros ya guardados) para recalcular predicciones Test por bloque y guardar matriz/κ/MCC por run y resumen; compuerta de fidelidad F1/Accuracy contra `full` | `src/metrics_supplement.py`, `results/final_kfold_metrics_full.csv`, `paper/tables/tabla_M1*`, `src/paper_figures.py` | 16/16 modelos con κ y MCC media±std sobre $n=25$; reconstrucción coincide con `final_kfold_results_by_fold_full.csv` dentro de tolerancia de fidelidad; fórmulas verificadas con `sklearn.metrics.cohen_kappa_score`/`matthews_corrcoef` |
| P1-04 | P1 | Parsimonia/memoria/tiempo no están en la M1 antigua | Tabla `Articulo` congelada en 7 columnas; M1 `full` no migrada | Migrar M1 `full` de 12 columnas con reglas activas, parámetros, inf. ms/muestra, mem. MB, parsimonia (`F1/100 params.`, `F1/regla`); completar κ/MCC y añadir fila RF | `Articulo/src/tablas/tabla_M1_comparativa_maestra.tex`, `paper/tables/tabla_M1*`, `src/paper_figures.py` | M1 con 16 modelos y 12 columnas; sin `---` en κ/MCC; notas explican fórmulas y unidades; sin overfull; tabla/figuras referenciadas |
| P1-05 | P1 | Ambigüedad TSK orden 0 vs. orden 1 y parámetros | Metodología sólo declara orden 0 para FIS puro y omite orden 1 del ANFIS/fórmula de conteo | Declarar explícitamente: FIS puro orden 0 (`14K + 22R`); ANFIS orden 1 (`14K + 22·8·R_act`); aclarar parámetros entrenables vs. estructurales y su efecto en M1; revisar todos los “Sugeno” | `Articulo/src/secciones/seccion3_metodologia.tex`, `seccion4_resultados.tex`, notas M1 | Fórmulas reproducen 1 494/2 490/3 486, 11 658/19 430/27 202 y 6 892 (GA+ANFIS B); orden 0/1 explícito; sin contradicción en Resumen/Metodología/Tabla |
| P1-06 | P1 | Eq. (1) no coincide con el fitness implementado | Fórmula editada a mano sin reflejar `lambda_cov`, ratio `TP_act/TP_total` ni definición de `P_invál` | Reescribir Eq. (1) exactamente como en `run_ga_anfis`/`run_ga_fis`; definir `w1,w2,w3`, `λ_cov=5.0`, `N_uncovered`, `P_invál` y reparación; verificar retórica de operadores | `Articulo/src/secciones/seccion3_metodologia.tex` | Eq. (1) y símbolos coinciden con `src/final_experiments.py` y `src/ga_optimizer.py`; `λ_cov` y `P_invál` definidos; no existe término min–max huérfano |
| P1-07 | P1 | No cumple doble ciego | Portada con autores afiliación, créditos UTM y comentarios identificables | Crear versión de envío anónima: `\author{Autor Anónimo}` (o equivalente permitido), sin `\institute`, sin créditos/agradecimientos identificables, comentarios sin nombres; conservar portada cámara-lista en archivo separado | `Articulo/src/portada/portada.tex`, `Articulo/articulo.tex`, nuevo `portada_camera.tex`/`docs` | Búsqueda en fuente y PDF de nombres reales/UTM/correos/proyecto = 0; `pdfinfo` sin autor identificable; enlaces a repo/código ausentes o anonimizados; versión cámara-lista preservada |
| P1-08 | P1 | `fig08` de permutación no integrada y figuras `full` no sincronizadas | `paper_figures.py` escribió en `paper/` mientras `Articulo/` quedó en `standard` | Copiar/regenerar figuras `full` a `Articulo/figures`; insertar `fig08` con caption trazable (5 modelos, 25 bloques, Δ Macro F1; variables principales) y revisar concordancia con CSV | `paper/figures/fig08_permutation_importance.*`, `Articulo/figures/*`, `Articulo/src/secciones/seccion4_resultados.tex` | `fig08` embebida y referenciada; hashes iguales a `paper/figures`; caption cita 5 modelos/$n=25$ y no sobreinterpreta; 4 figuras caben en 12 páginas |
| P1-09 | P1 | Resumen/§4/§5.1/Conclusiones desactualizados y con hipótesis no contrastada | Texto redactado sobre `standard` y partición fija; nunca se actualizó al cerrar `full` | Reescribir Resumen (150–250 palabras), §4, §5.1 y §6 con `full`: DT 0.9829±0.0042 líder bruto; GA+ANFIS C 0.9778±0.0076, B 0.9761±0.0063, A 0.9740±0.0070; GA+ANN 0.9757±0.0082; reportar RF K-Fold al completar P1-02; eliminar hipótesis de sobreajuste no verificado o etiquetarla como conjetura; reportar $p$ como desigualdad, no `0` literal | `portada.tex`, `seccion4_resultados.tex`, `seccion5_discusion.tex`, `seccion6_conclusiones.tex` | Cero cifras `standard` (0.9625, 0.9812, 0.9977 como resultado K-Fold); cada número enlaza a CSV `full`; Friedman $\chi^2=109.016$ y Wilcoxon $n=25$ ($p\le7.33\times10^{-4}$) correctos; narrativa honesta de liderazgo DT y GA+FIS negativo |
| P1-10 | P1 | M1/M2/M3/FULL fuera de `Articulo`; tablas viejas | `paper/` generado aparte y manuscrito congelado | Llevar M1 actualizada a `Articulo/src/tablas`; decidir M2/M3 sólo si caben (por defecto reportar Friedman/Wilcoxon clave en texto y mantener M2/M3 fuera del cuerpo); sustituir toda tabla antigua | `Articulo/src/tablas/*.tex`, `paper/tables/*`, `src/paper_figures.py`, `seccion4_resultados.tex` | Tablas del PDF = artefactos `full` actualizados; sin tablas huérfanas sin citar; M1 16×12; M2/M3 no consumen páginas si riesgo de overflow |
| P2-11 | P2 | Reproducibilidad/hiperparámetros incompletos | Presets `full` no documentados en el artículo; ambigüedad semilla partición vs. semilla experimental; coste computacional ausente | Añadir párrafo/tabla compacta: 2 200 muestras, 22 clases, 7 variables; K-Fold estratificado 5 folds, `split_seed=42`; semillas {10,20,30,40,50}; 25 bloques/modelo; presupuesto `full` por familia (pop/gen/epochs); Pareto seed=10 fold=1 (12 puntos); ablación refs A seed=50 fold=4, B seed=30 fold=4, C seed=40 fold=5; RF 300 árboles; CPU, 67.1 h totales; librerías (`pyproject`) | `seccion3_metodologia.tex`, `seccion5_discusion.tex`, `README` sólo si se pide | Configuración coincide con `ExperimentConfig.full`/`final_runs_full.json`; límites de coste citados; distinción seed partición/semilla experimental explícita; declaración de disponibilidad anónima sin enlaces identificables |
| P2-12 | P2 | Erratas, tipografía y notación estadística | Varias pasadas manuales sin verificación final | Pasada de corrección: “agrónomo”, tildes, comillas, “Takagi–Sugeno–Kang”, espacios de `\%`, unidades, macros, referencias cruzadas, `p` como desigualdad/valor mínimo, sin `??`, captions sincronizados y figuras referenciadas; regenerar `articulo.md` al final | `Articulo/src/**/*.tex`, `Articulo/articulo.md` | Revisión ortográfica y de consistencia sin errores; `p` no aparece como `0`; `articulo.md` generado desde `.tex` y claves `[@clave]` coinciden con `.bib` |
| P2-13 | P2 | Bibliografía insuficiente (9 referencias) | Sólo referencias semilla del proyecto | Añadir 8–9 fuentes verificadas (DOI/Crossref): Breiman RF, Kingma & Ba Adam, Cohen κ, Gorodkin MCC, Friedman, Wilcoxon, scikit-learn, PyTorch y opcional MacQueen K-means; citar cada una donde corresponde | `Articulo/referencias.bib`, `seccion1/3/5` | 17–18 entradas; todas citadas y resueltas con `bibtex`; sin entradas duplicadas ni metadatos inventados; salida `splncs04` limpia |
| P2-14 | P2 | Riesgo de overflow de 12 páginas y tablas/figuras | Añadir figura, referencias y ampliar M1 a 12 columnas | Aplicar presupuesto §6; compilar con `pdflatex`+`bibtex`; si excede, recortar en orden: (1) eliminar fig01 (mantener M1), (2) comprimir metodología, (3) acortar discusión, (4) mover M2/M3 fuera; nunca ocultar métricas exigidas ni bajar referencias de 16 | `Articulo/articulo.tex`, `Articulo/src/secciones/*.tex` | PDF exactamente ≤12 páginas (objetivo 12/12), 0 errores LaTeX, 0 overfull boxes; todas las figuras/tablas referenciadas; sin líneas desbordadas |
| P3-15 | P3 | Trazabilidad de ejecución/commits pendiente | No se ha autorizado ningún cambio/commit; hay artefactos sin trackear | Tras aprobación y ejecución: verificar inventario, ejecutar tests/compilación, resumir archivos y mensaje de commit; sólo entonces `git add`/`git commit` local si el usuario lo pide; **nunca `git push`** | `git status`, archivos nuevos/modificados, `docs/17_verificacion_plan_8_5.md` (nuevo) | `results/final_runs_full.json` intacto (hash/estado revisado); artefactos esperados existen; `git status` revisado; 0 `push`; resumen de commit presentado antes |
| P3-16 | P3 | Sincronización de versiones Markdown/actas de verificación | `Articulo/articulo.md` puede quedar desfasado tras editar `.tex` | Al cerrar Fase 3, regenerar `articulo.md` con `pandoc` y validar claves de citación; crear `docs/17_verificacion_plan_8_5.md` con matriz de comprobaciones y comandos | `Articulo/articulo.md`, `docs/17_verificacion_plan_8_5.md` | `.md` contiene cifras `full` y sin `<PENDIENTE_FULL>`; round-trip sin errores; todas las filas P1/P2 de esta matriz tienen evidencia PASS/EXCEPCIÓN documentada |

---

## 5. Fases de ejecución 0–4

### Fase 0 — Congelamiento, línea base y aprobación del plan (≈0.5 h)

- Leer/registrar hashes de `results/final_runs_full.json`, `Articulo/articulo.pdf`, `Articulo/referencias.bib` y figuras actuales; confirmar estado git sin tocar nada.
- Fijar el conjunto de aceptación de este plan (12 páginas, 0 errores, 0 overfull, 16 modelos, κ/MCC completos, doble ciego, 17–18 refs verificadas).
- **Gate:** usuario aprueba plan y responde las ≤5 decisiones (§8). No se modifica ningún archivo del manuscrito antes de este gate.

### Fase 1 — Suplemento ligero de artefactos: RF K-Fold + κ/MCC completos (≈3–6 h de trabajo; ≈0.5–1.5 h de cómputo)

- Implementar `src/metrics_supplement.py` (o modo `--metrics-only` equivalente) que:
  1. Carga `results/final_runs_full.json` y reconstruye los 15 modelos por cada bloque (fold, seed) usando los cromosomas/hiperparámetros guardados; no re-ejecuta la búsqueda del GA.
  2. Ejecuta **Random Forest** en los 25 bloques con el mismo protocolo Train/Val/Test y `MinMaxScaler` ajustado en Train; guarda métricas por run.
  3. Calcula matriz de confusión 22×22, Accuracy, Macro F1, **Cohen κ** y **MCC multiclase** por run para los 16 modelos.
  4. Verifica fidelidad contra `final_kfold_results_by_fold_full.csv` (F1 y Accuracy); si la reconstrucción falla de forma material, detenerse y escalar a la decisión 1B (re-ejecución completa) sin inventar métricas.
  5. Emite artefactos nuevos con sufijo `_full` coherente o `final_*_full_supp.*`: `final_kfold_metrics_full.csv`, `final_rf_kfold_full.csv`, resumen κ/MCC, y actualiza/reconstruye M1 (16 modelos) y opcionalmente Friedman/Wilcoxon con RF.
- **Gate:** 16 modelos × 25 bloques = 400 evaluaciones principales registradas; fidelidad de 15 modelos reconstruidos aprobada; RF con 25 bloques; `paper_figures.py --tag full` regenera M1/figuras sin errores. Si se elige decisión 1A, no se toca `results/final_runs_full.json` y no se lanza `--mode full`.

### Fase 2 — Reescritura e integración del manuscrito (≈4–6 h)

- Ejecutar en orden: (1) portada anónima; (2) Metodología (dataset, semillas, TSK órdenes/fórmulas, Eq. (1), hiperparámetros, RF); (3) Resultados con M1 actualizada, figuras `full` (fig01/fig02/fig05/fig08) y cifras estadísticas corregidas; (4) Resumen y Sección 5.1/Conclusiones reescritos con `full` y narrativa honesta; (5) bibliografía ampliada y verificada; (6) erratas y consistencia de notación.
- Sincronizar `Articulo/figures` con `paper/figures` `full` y regenerar tablas desde `paper/tables`/`paper_figures` (sin editar a mano tablas generadas).
- **Gate:** no quedan cifras `standard`, `<PENDIENTE_FULL>`, autores reales, ni afirmaciones sin respaldo; todas las filas P1/P2 de la matriz tienen acción aplicada.

### Fase 3 — Compilación, presupuesto de páginas y verificación automática (≈1.5–2.5 h)

- Compilar `Articulo/articulo.tex` con `pdflatex`/`bibtex` (dos pasadas), revisar `articulo.log` y `articulo.blg`; comprobar `Pages ≤ 12`, `0 errors`, `0 overfull` y referencias resueltas.
- Ejecutar comprobaciones automáticas: `pdftotext` sobre PDF para nombres/UTM/PENDIENTE_FULL/p=0; `pdfinfo`; grep de claves bib; verificación de que cada cifra del Resumen/§4/§5/§6 existe en CSV; verificación de PDFs de figuras y tamaño; regenerar `Articulo/articulo.md` con `pandoc` y validar claves.
- Crear `docs/17_verificacion_plan_8_5.md` con la matriz evidencia/estado y comandos ejecutados.
- **Gate:** `0 errores`, 12/12 páginas como máximo, todas las compuertas pasan; si no, aplicar recortes del presupuesto §6 y volver a compilar.

### Fase 4 — Revisión simulada, cierre y commit local opcional (≈2–3 h)

- Simular revisión COMIA con rúbrica de 10 puntos: claridad del problema, originalidad, rigor metodológico, validez estadística, interpretabilidad/XAI, reproducibilidad, calidad de figuras/tablas, honestidad de limitaciones, anonimato, adherencia LLNCS; verificar que cada debilidad del diagnóstico 6.8 tiene respuesta explícita en el manuscrito.
- Comprobar que `results/final_runs_full.json` no cambió y que los artefactos nuevos existen.
- Presentar al usuario el resumen de archivos y el mensaje de commit; **sólo si lo autoriza**, hacer commit local. **Nunca `git push`**.
- **Gate final:** ≥8.5/10 en la rúbrica interna y envío listo antes del 17-ene-2027; congelar cambios el 10-ene-2027 para margen de revisión.

---

## 6. Presupuesto exacto de páginas (LLNCS, límite 12/12)

Objetivo de maquetación: **12.00 páginas exactas como máximo**, incluyendo título, resumen, palabras clave, tablas, figuras, créditos y bibliografía. Presupuesto asignado (en páginas; la suma es exactamente 12.00):

| Bloque | Contenido comprometido | Páginas asignadas | Acumulado |
|---|---|---:|---:|
| Portada + Resumen + Keywords + inicio §1 | Título, autor anónimo (sin institute), resumen 150–250 palabras, keywords, apertura de Introducción | 1.00 | 1.00 |
| §1 Introducción (resto) | Motivación, brecha, contribuciones (4 bullets), organización | 0.75 | 1.75 |
| §2 Trabajos relacionados | RF/modelos convencionales, ANFIS/TSK, XAI, GA; citas nuevas | 0.65 | 2.40 |
| §3 Metodología | Dataset/universos, K-Fold y semillas, modelos (15+RF), ANFIS/TSK orden 1, AG/Eq. (1), reparación, métricas, reproducibilidad | 2.65 | 5.05 |
| §4 Resultados | M1 (16 modelos, 12 columnas), fig01, fig02, fig05, fig08, análisis de cifras `full`, Friedman/Wilcoxon, ablación/error, sin M2/M3 completas en cuerpo | 3.95 | 9.00 |
| §5 Discusión | §5.1 reescrita (DT vs. RF/GA+ANFIS), GA+FIS negativo, coste/beneficio, hipótesis (cautela), limitaciones y validez | 1.40 | 10.40 |
| §6 Conclusiones | Hallazgos `full`, limitaciones y trabajo futuro | 0.45 | 10.85 |
| Créditos/declaración de intereses | Texto anónimo permitido; sin nombres/institución/proyecto identificables | 0.15 | 11.00 |
| Referencias | 17–18 referencias verificadas en `splncs04` | 1.00 | **12.00** |

**Regla de recorte si el PDF supera 12 páginas (en este orden):**
1. Eliminar `fig01_kfold_boxplot_f1` (M1 y texto conservan media±std); mantener `fig02`, `fig05`, `fig08`.
2. Comprimir §3 (repetir menos la descripción de arquitectura; conservar fórmulas y presupuesto de hiperparámetros).
3. Acortar §5 (discusión) sin eliminar cifras de GA+FIS negativo, coste ni limitaciones.
4. Reducir tamaño de figuras a `0.42\textwidth`/`0.45\textwidth` manteniendo legibilidad LLNCS; nunca usar cuerpo menor a `\scriptsize` en tablas.
5. No recortar: métricas exigidas (κ/MCC/parsimonia/tiempo/memoria), referencias mínimas 16–17, anonimización, Eq. (1) exacta.

**Composición de figuras prevista:** 4 figuras (`fig01`, `fig02`, `fig05`, `fig08`); las 7 restantes de `paper/figures` y `rigor01–03` quedan como material suplementario/artefactos, no en el cuerpo por límite de páginas. Tablas M2/M3 permanecen en `paper/tables/` fuera del cuerpo; Friedman/Wilcoxon se reportan en texto con $\chi^2$, $n$ y $p$.

---

## 7. Estimación de tiempos, riesgos y criterios de aceptación

### 7.1 Estimación de esfuerzo y calendario

| Fase | Trabajo | Esfuerzo activo | Cómputo | Fecha objetivo |
|---|---|---:|---:|---|
| Fase 0 | Aprobación, congelamiento, hashes | 0.5 h | 0 | 23–24 dic 2026 |
| Fase 1 | Suplemento RF + κ/MCC + verificación de fidelidad | 3–6 h | ≈0.5–1.5 h CPU (a confirmar con smoke test) | 24–28 dic 2026 |
| Fase 2 | Reescritura/integración manuscrito + referencias | 4–6 h | 0 | 29 dic–5 ene 2027 |
| Fase 3 | Compilación, páginas, revisiones, `.md` y verificación | 1.5–2.5 h | 0 | 6–9 ene 2027 |
| Fase 4 | Revisión simulada, cierre, commit local opcional | 2–3 h | 0 | 10–14 ene 2027 |
| **Total** | **Sin re-ejecutar `full`** | **≈11–18 h** | **≈0.5–1.5 h** | **Congelar 10-ene; enviar antes 17-ene** |

Alternativa 1B (re-ejecución `full` con RF y métricas integrados): **≈60–70 h de CPU** adicionales (el `full` actual consumió 67.1 h acumuladas; ~84 % en búsqueda GA de ANFIS) y reescritura de checkpoint/artefactos; si se elige, debe iniciarse antes del 26-dic para dejar margen de análisis y redacción. No es la ruta recomendada si la reconstrucción ligera pasa fidelidad.

### 7.2 Riesgos y mitigación

| Riesgo | Prob. | Impacto | Mitigación / disparador |
|---|---|---|---|
| Reconstrucción de modelos desde checkpoint no reproduce exactamente `full` (variación numérica/seed) | Media | Alto | Compuerta de fidelidad contra F1/Accuracy `full`; tolerancia explícita; si falla, no publicar métricas reconstruidas y escalar a 1B o reportar sólo modelos auditados |
| RF cambia rankings o pruebas estadísticas y obliga a reescribir narrativa | Alta | Medio | Ejecutar Fase 1 antes de redactar §4/§5; narrar resultados reales (DT lidera; GA+ANFIS C/B; RF como baseline fuerte) sin seleccionar métricas |
| Overflow de 12 páginas por M1 de 12 columnas + fig08 + 17–18 refs | Alta | Alto | Presupuesto §6 y recorte ordenado; compilar cada subsección; eliminar fig01 primero |
| Anonimización incompleta (comentarios, créditos, metadatos, nombres) | Media | Alto | Búsqueda automática en `.tex` y PDF de nombres/UTM/correos/proyecto/repo; `pdfinfo`; revisión final independiente |
| Referencias nuevas con DOI/metadatos erróneos o no verificables | Media | Medio | Verificar cada entrada con Crossref/DOI; no añadir fuentes no verificadas; BibTeX limpio; objetivo 17–18 |
| `final_runs_full.json` o artefactos `_full` se corrompen/sobrescriben | Baja | Alto | No editar checkpoint; escribir artefactos suplementarios con nombre nuevo; hash de control en Fase 0/3; no relanzar `full` por defecto |
| Erratas residuales/captions con cifras viejas | Media | Medio | Matriz de trazabilidad cifra↔CSV; `pdftotext` y grep de valores `standard`; revisión simulada |
| Tiempo insuficiente si se elige re-ejecución completa | Baja/Media | Alto | Congelar decisión 1 en Fase 0; si 1B, arrancar antes del 26-dic y mantener plan de recorte; fecha límite dura 17-ene |
| Regla git: push accidental | Muy baja | Alto | Prohibido `git push` en todo el flujo; sólo commit local tras autorización y resumen previo |

### 7.3 Criterios de aceptación para declarar ≥8.5/10

1. **Científico:** 16 modelos en K-Fold con $n=25$; RF incluido; M1 con κ/MCC/parsimonia/tiempo/memoria completos y sin `---`; resultados `full` en todo el texto; GA+FIS reportado como resultado negativo; limitaciones honestas.
2. **Metodológico:** Eq. (1) idéntica al código; orden TSK 0/1 y fórmulas de parámetros explícitos; hiperparámetros `full`, semillas, bloques y coste computacional documentados; fidelidad de reconstrucción verificada.
3. **Fraude/anonimato:** doble ciego limpio en PDF y fuente; sin auto-referencias identificables; créditos anonimizados; versión cámara-lista separada.
4. **Presentación:** PDF ≤12 páginas (objetivo 12/12), 0 errores LaTeX, 0 overfull, todas las tablas/figuras referenciadas, `fig08` integrada, 17–18 referencias verificadas.
5. **Trazabilidad:** cada fila P1/P2 de la matriz §4 con evidencia PASS en `docs/17_verificacion_plan_8_5.md`; `articulo.md` sincronizado; `results/final_runs_full.json` intacto; sin `push`.

---

## 8. Preguntas de decisión (máximo 5)

1. **Ruta para κ/MCC y Random Forest:** ¿apruebas la **vía ligera recomendada** (reconstruir modelos finales desde el checkpoint `full` + RF en K-Fold; ~0.5–1.5 h de CPU, sin repetir las 67 h) o prefieres **re-ejecutar `--mode full`** con métricas/RF integrados (~60–70 h) o limitar κ/MCC a los 3 modelos B ya auditados?
2. **Random Forest en las pruebas estadísticas:** ¿lo incluimos como **modelo 16 en M1 y en Friedman/Wilcoxon** (recomendado, con $n=25$), o sólo como fila baseline en M1 y mantenemos los tests sobre los 15 modelos originales?
3. **Figuras bajo límite de 12 páginas:** ¿aceptas el plan de **4 figuras** (`fig01`, `fig02`, `fig05`, `fig08`) y, si hay overflow, eliminar primero `fig01` (recomendado), o prefieres fijar desde ya sólo 3 figuras (por ejemplo, quitar `fig01` o `fig02`)?
4. **Anonimización y cámara-lista:** ¿creamos una **portada de envío anónima separada** (`Autor Anónimo`, sin instituto, sin créditos UTM) y conservamos los datos reales del equipo en un archivo de cámara-lista no incluido en el PDF de revisión?
5. **Bibliografía y sincronización final:** ¿autorizas añadir **8–9 referencias verificadas** (total 17–18: RF, Adam, κ, MCC, Friedman, Wilcoxon, scikit-learn, PyTorch y opcional K-means) y regenerar `Articulo/articulo.md` desde el `.tex` al cerrar la Fase 3? ¿Confirmas que, tras tu aprobación, ejecute Fases 0–3 y sólo haga commit local si lo pides expresamente (sin `push`)?
