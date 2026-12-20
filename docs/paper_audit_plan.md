# Plan de auditoría del paper — pre-vuelo `--mode full`

**Fecha:** 2026-12-20  
**Repositorio:** `/home/m4r10/Documents/projects/neuro-fuzzy-croop` (rama `main`, HEAD `691f20e`)  
**Alcance:** auditoría de solo lectura de código, artefactos y reporte. No se ejecutó `--mode full`, no se borró ningún artefacto y no se modificó ningún archivo del repositorio durante la auditoría; el único archivo nuevo es este documento.

## Veredicto

> **BLOQUEADO**  
> No es seguro lanzar/publicar el modo `full` todavía. El CLI `--mode full` no existe en `HEAD`, el modo `standard` publicado se generó con código anterior sin cromosomas por run (artefactos de auditoría con 1 fold), el presupuesto de tiempo está subestimado y el reporte contiene afirmaciones numéricas/captions que no coinciden con los CSV. Abajo se detallan los bloqueos, la evidencia y el plan de corrección para pasar a **APROBADO**.

---

## 1. Resumen ejecutivo

| Área | Estado | Evidencia breve |
|---|---|---|
| Protocolo anti-fuga (K-Fold, escalado, selección por Validation) | **OK** | `StratifiedKFold(5, shuffle=True, random_state=42)`, scaler solo Train, Test solo evaluación, asserts de disjunción. |
| CLI oficial `run_final_experiments.py` | **BLOQUEADO** | Ausente en `HEAD`; eliminado en `7370bd0`, recuperable de `7370bd0^`. |
| Consistencia `standard` vs `full` | **BLOQUEADO** | `final_runs_final_standard.json` no tiene `best_centers/best_sigmas/best_mask`; módulos 2–5 reportan `n_folds_evaluated=1`. |
| Presupuesto de cómputo `full` | **BLOQUEADO** | Estimación mínima **16.56 h** solo en runs principales, sin overhead de auditoría; el reporte afirma 8–12 h. |
| Integridad estadística y coherencia de captions | **BLOQUEADO** | 7/7 Wilcoxon no significativos; Pareto se decide con Val pero el texto dice Test; cifras erróneas en sección 3/4/abstract. |
| Reporte `.tex` actual (estructura y rutas) | **OK con correcciones** | 21 `\includegraphics`, 21 rutas existentes, sin secciones/labels duplicados; varios captions y cifras a corregir. |
| Curaduría vigente `docs/15` | **PARCIAL** | Sus bloqueos 1–2 (19 rutas rotas, secciones duplicadas) son obsoletos (se referían al antiguo `.md`); quedan cifras erróneas y recomendaciones desactualizadas. |

---

## 2. Auditoría pre-vuelo de `--mode full`

### 2.1 CLI oficial ausente en `HEAD` — **BLOQUEANTE**

- `run_final_experiments.py` **no existe** en el árbol de trabajo ni en `HEAD` (`691f20e`).
- Historial: existía en `7370bd0^` (añadido en `7bf7f90`) y fue eliminado en `7370bd0` (`docs: reporte`).
- Recuperable sin pérdida con:
  ```bash
  git show 7370bd0^:run_final_experiments.py
  ```
- `src/final_experiments.py` solo expone `config_from_mode()` y `run_from_mode()`; no tiene `main`, `argparse` ni bloque `if __name__ == "__main__"`.
- Aun así, las instrucciones oficiales siguen prometiendo el comando inexistente:
  - `README.md:20,84,149,152,155`
  - `docs/07_flujo_del_codigo.md:392-393,418`
  - `docs/14_entrega_final_kfold_auditoria.md:78` (sección “Cómo ejecutar la corrida oficial `--mode full`”)
  - `reporte/src/secciones/seccion3_resultados.tex:9` (nota del modo `standard`/`full`).

**Consecuencia:** cualquier intento de ejecutar `uv run python run_final_experiments.py --mode full ...` falla con “No such file or directory”. Debe restaurarse el CLI o añadirse un `main`/`argparse` equivalente y probarse con un smoke test antes de correr `full`.

### 2.2 Presets `standard` vs `full` (extraídos de `ExperimentConfig`)

| Parámetro | `standard()` (usado para artefactos actuales) | `full()` | Factor de costo aproximado |
|---|---:|---:|---:|
| `n_splits` | 5 | 5 | 1× |
| `split_seed` | 42 | 42 | — |
| `seeds` | `(10,)` | `(10, 20, 30, 40, 50)` | 5× |
| `pop_ann / gen_ann` | 12 / 10 | 30 / 50 | 12.5× (más épocas fast 6→10) |
| `epochs_ann_fast / final` | 6 / 30 | 10 / 30 | — |
| `pop_fis / gen_fis` | 15 / 15 | 30 / 50 | 6.67× |
| `pop_anfis / gen_anfis` | 15 / 15 | 30 / 50 | 6.67× |
| `epochs_anfis_fast / final` | 6 / 30 | 6 / 30 | 1× |
| `pop_pareto / gen_pareto` | 8 / 8 | 30 / 50 | 23.4× |
| `epochs_pareto_fast / final` | 4 / 20 | 6 / 30 | 1.5× |
| `pareto_fold`, `pareto_seed` | 1, 10 | 1, 10 | 1 fold, 1 semilla |
| `weights`, `pareto_weights` | `(0.75, 0.15, 0.10)` y 4 combinaciones | igual | — |
| `lambda_cov` | 5.0 | 5.0 | — |

Notas:
- El modo `full` **no** multiplica por 5 el barrido de Pareto ni la ablación de reglas/cobertura: esos módulos siguen anclados a `pareto_seed=10`, `pareto_fold=1` o a la partición fija de Avance 2 (ver §5). El aumento de 5 semillas aplica a los 75 runs principales (15 modelos × 5 folds × 5 semillas).
- El número de semillas aparece en `final_runs_*.json` → `config.seeds`; el `split_seed=42` es la semilla de partición K-Fold, no la semilla experimental (`seed=10`). El reporte debe distinguir ambas.

### 2.3 Conteo esperado de runs

| Componente | `standard` (actual) | `full` (esperado) |
|---|---:|---:|
| Modelos principales (15 modelos × 5 folds × semillas) | 75 | 375 |
| Pareto (3 sistemas × 4 pesos; fold 1, seed 10) | 12 | 12 |
| Coverage Ablation (Avance 2, partición fija) | 1 | 1 |
| Rule Ablation & Diagnostics (referencia) | 1 | 1 |
| **Total** | **89** | **389** |

Verificación actual: `results/final_runs_final_standard.json` tiene exactamente 89 runs, `config.mode="standard"`, `config.seeds=[10]`, `n_splits=5`.

### 2.4 Presupuesto de tiempo — **BLOQUEANTE**

Suma real de `train_time_s` de los 75 runs principales de `standard`:

| Grupo | Runs `standard` | `train_time_s` (s) | Factor hacia `full` | Estimación `full` (h) |
|---|---:|---:|---:|---:|
| MLP Base + Decision Tree | 10 | 2.99 | 5× | 0.00 |
| ANFIS sin GA A/B/C | 15 | 16.33 | 5× | 0.02 |
| FIS Puro A/B/C | 15 | 0.00* | 5× | 0.00 |
| GA+FIS A/B/C | 15 | 14.71 | 5 × (30·50)/(15·15) = 33.3× | 0.14 |
| GA+ANN | 5 | 127.45 | 5 × (30·50)/(12·10) × (10/6) ≈ 104.2× | 3.69 |
| GA+ANFIS A/B/C (principal) | 15 | 1,224.71 | 5 × (30·50)/(15·15) = 33.3× | 11.34 |
| **Subtotal principal** | **75** | **1,386.18** (~23.1 min) | — | **~16.56 h** |
| GA+ANFIS Pareto A/B/C | 12 | 140.18 | (30·50)/(8·8) × (6/4) = 35.2× | 1.37 |
| **Total runs principales + Pareto** | **87** | **1,526.36** | — | **~17.93 h** |

\* El tiempo de FIS Puro no queda registrado como `train_time_s` (sin entrenamiento); el subtotal principal de 1,386.18 s no lo incluye, pero su costo es despreciable.

- **Conclusión:** el modo `full` toma **≥ ~16.6 h** solo de entrenamiento de runs principales; incluyendo Pareto **~17.9 h**, y **sin contar** el overhead de auditoría multi-fold/multi-semilla (§5.2). El texto `seccion3_resultados.tex:9` (“entre 8 y 12 horas en CPU”) subestima el costo por un factor ≥ 1.4–2×.
- `src/final_experiments.py:1569` ya limita hilos: `torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))` con `nproc=8`. Mejora segura opcional antes de medir: añadir `torch.set_num_interop_threads(1)` y/o variables `OMP_NUM_THREADS`/`MKL_NUM_THREADS` acordes; no garantiza reducción sin medir.
- La reanudación por checkpoint (`RunCheckpoint`) existe pero **no se probó end-to-end** (solo revisión estática): validar con un smoke test `--mode fast --folds 2` y reanudación interrumpida antes de comprometer horas de cómputo.

### 2.5 Checkpoint y reanudación

- `RunCheckpoint`: escribe `results/final_runs_<tag>.json` con escritura atómica (`.tmp` + `os.replace`), valida que el `config` del checkpoint coincida con el actual y cachea por `run_key`.
- Riesgo: si se lanza `full` con `tag=full` sin `--force` sobre un JSON mal formado o de otra configuración, debe abortar por validación de config; verificar en el smoke test.
- `final_runs_final_standard.json` actual no contiene `best_centers/best_sigmas/best_mask` (ver §5.1), por lo que **no** sirve como checkpoint de cromosomas para los módulos de auditoría.

### 2.6 Entorno de ejecución

- `.venv/bin/python` (3.12.16) **no tiene `torch`** (`ModuleNotFoundError`); `uv` está disponible en `/home/m4r10/.local/bin/uv`.
- `pyproject.toml` exige Python `>=3.12,<3.13` y `torch` CPU desde índice `pytorch-cpu`; `nproc=8`.
- **Pendiente de verificación bloqueante:** ejecutar en un entorno con `torch` (p. ej. `uv run python -c ...`, previsiblemente descargando caché) que:
  1. `import torch` funciona;
  2. un run de prueba con `HEAD` persiste realmente `best_centers`, `best_sigmas`, `best_mask` en `final_runs_<tag>.json` para GA+ANFIS (A/B/C) y `units`/`activation`/etc. para GA+ANN;
  3. `load_ga_chromosomes_from_checkpoint(tag)` devuelve >1 `(fold, seed, system)` con cromosoma completo.
- No se probó todavía (no se ejecutó entrenamiento ni instalación).

---

## 3. Integridad metodológica: fuga de datos y protocolo

Verificado en código y artefactos:

- **Partición:** `src/data_loader.py` usa `StratifiedKFold(n_splits=5, shuffle=True, random_state=split_seed=42)`; por fold: Train interno 1,320, Validation 440, Test 440; 2,200 filas, 22 clases con 100 muestras cada una, 0 duplicados. Asserts de disjunción Train/Val/Test activos.
- **Escalado:** `MinMaxScaler` se ajusta exclusivamente con `X_train` de cada fold; los conjuntos de Val/Test solo se transforman.
- **Selección y evaluación (`src/final_experiments.py`):**
  - `assert_no_leakage(folds)` al inicio del pipeline.
  - `_prepare_rule_system` usa solo datos de Train (K-Means por cultivo).
  - Baselines, GA+ANN, GA+FIS y GA+ANFIS entrenan con Train/Val; el fitness/early stopping/mejor cromosoma se decide con Validation.
  - Test se consulta una sola vez para la métrica final de cada run.
  - La ablación de reglas y los módulos de explicabilidad operan sobre Validation/Test según su definición; `export_best_chromosomes` elige al ganador por **`val_macro_f1`**.
  - `build_summary` reporta `best_test_macro_f1`/`best_seed`/`best_fold` solo como descriptivo del mejor run por Test; no selecciona modelos para entrenamiento.
- **Auditoría de reconstrucción (`src/final_audit.py`):**
  - `reconstruct_fold_models` reajusta el scaler solo con Train y reconstruye MLP/GA+ANN/ANFIS B/GA+ANFIS B desde cromosoma.
  - `validate_fidelity` exige coincidencia con métricas históricas en Test (`atol=1e-3` para FIS/ANFIS/GA+ANFIS B, `5e-3` GA+ANN, `1.5e-2` MLP) y comprueba F1 y Accuracy; sin embargo, **la fidelidad no detecta fuga por sí sola** (solo verifica reproducibilidad), por lo que no debe presentarse como “prueba de ausencia de fuga” per se.
  - `src/master_table.py` (`verify_accuracy` y enriquecimiento) también revisado: consistente con `verify_accuracy(runs_df)`.

**Riesgo de reproducibilidad del `standard` publicado:** los artefactos actuales se generaron en el commit `7bf7f90` (antes de que `HEAD` añadiera los campos de cromosomas a los registros de runs). Re-ejecutar `standard` con `HEAD` reproducirá métricas deterministas (mismos seeds/folds), pero **añadirá** los campos de cromosomas; por tanto, los JSON actuales no demuestran por sí mismos la persistencia de cromosomas de `HEAD`.

---

## 4. Estado de artefactos `standard` vs capacidad de `full`

### 4.1 Cromosomas por run ausentes en `standard` — **BLOQUEANTE**

- En `HEAD`, `run_ga_anfis` (`src/final_experiments.py:1257`) y `run_ga_fis` (`:1052`) agregan al `extra` del registro: `best_centers`, `best_sigmas`, `best_mask`; `run_ga_ann` guarda `units`, `activation`, `use_batchnorm`, `dropout_rate`, `learning_rate`.
- El JSON `results/final_runs_final_standard.json` **no** contiene esos campos (`centers`/`best_centers`/`best_sigmas`/`best_mask` ausentes; también ausentes en `git show 7bf7f90:results/final_runs_final_standard.json`).
- `export_best_chromosomes` (`src/final_experiments.py:2180-2233`) elige un solo ganador por `model_key` (`max` por `val_macro_f1`) entre los runs; en `standard` hay 5 folds y 1 semilla, así que exporta 1 fold/seed por modelo. Para modelos no–GANFIS sin `best_centers`, rellena desde `rule_ablation_rec` (`mfs_comparison`/`pruning_grids`) solo para GA+ANFIS.

### 4.2 Consecuencia: módulos 2–5 con `n_folds_evaluated=1`

| Artefacto | Filas | Columna `n_folds_evaluated` | Implicación |
|---|---:|---|---|
| `results/final_auditoria_aciertos_fallas_por_cultivo.csv` | 66 (3 modelos × 22 cultivos) | `1` en todas | Una sola evaluación (fold/seed ganador) |
| `results/final_comparativa_permutation_importance.csv` | 35 (5 modelos × 7 variables) | `1` | Permutation importance de un solo fold/semilla |
| `results/final_falsas_alarmas_por_cultivo.csv` | 66 | `1` | Falsas alarmas de un solo fold/semilla |
| `results/final_umbrales_fisicos_sin_vs_con_ga.csv` | 105 | `1` | Umbrales de un solo fold/semilla |

- En `HEAD`, `load_ga_chromosomes_from_checkpoint(tag)` (`src/final_audit.py:405-503`) lee primero `results/final_best_chromosomes.json` (ganador global por `model_key`) y **luego** añade desde `final_runs_<tag>.json` solo claves `(fold, seed, system)` aún ausentes. En `standard` solo el ganador de GA+ANFIS B tiene `centers/sigmas/mask`, por lo que `ga_b_entries` tiene un único elemento y los módulos 2–5 evalúan 1 fold.
- Con un `full` generado en `HEAD`, si todos los runs GA+ANFIS tienen `best_centers/best_sigmas/best_mask` persistidos, `ga_b_entries` debería contener hasta 25 pares `(fold, seed)` (5 folds × 5 semillas) y los módulos 2–5 agregarían sobre ellos (`n_folds_evaluated=25`). **No está probado** (requiere el smoke test del §2.6).
- **Riesgo de costo no estimado:** en `build_artifacts` (`src/final_experiments.py:2632-2740`), por cada `(fold, seed)` de `ga_b_entries` se llama a `reconstruct_fold_models` (reentrena MLP/GA+ANN/ANFIS B y reconstruye GA+ANFIS B), ejecuta permutation importance con 20 repeticiones × 5 modelos y auditorías por cultivo. Pasar de 1 a 25 iteraciones puede añadir **varias horas** al `full`; debe medirse en un smoke test o en una corrida parcial antes de fijar presupuesto.
- **Riesgo de colisión de `final_best_chromosomes.json` global:** el archivo no está separado por `tag` (7 entradas: GA+ANN, GA+FIS A/B/C, GA+ANFIS A/B/C). En un mismo pipeline `export_best_chromosomes` lo sobrescribe antes de cargarlo, pero si se mantienen corridas `standard` y `full` en el mismo repo o se reanuda con otro tag, las entradas del ganador global de un tag pueden prevalecer para la clave `(fold, seed, system)` coincidente. Conviene tag-scopear el JSON o verificar que el run actual lo regenera siempre antes de usarlo.

### 4.3 Coverage Ablation: estudio de caso de partición fija (no K-Fold)

- `Coverage Ablation` (`src/final_experiments.py:1692-1700`, `run_avance2_coverage_case_study`) usa `results/avance2_ga_state.npz` y la partición fija de Avance 2, **no** el esquema K-Fold final; el registro tiene `seed=42`, `fold=0`, `source` de Avance 2.
- Valores reales: `uncovered_before=3` → `uncovered_after=0`; `macro_f1_before=0.9720` → `macro_f1_after=0.9771`; cultivos sin cobertura antes: `jute`, `pomegranate`, `rice` (3), después cobertura 1 regla; F1 `jute 0.7097 → 0.9756`, `rice 0.8000 → 0.9744`, `pomegranate 1.0 → 1.0`; reglas reactivadas `[41, 97, 104]`.
- **Acción:** en el reporte y captions debe etiquetarse explícitamente como “estudio de caso sobre la partición fija de Avance 2 (semilla 42)”, no como resultado K-Fold ni como cobertura media de los 5 folds. La figura `final_class_coverage_rice_jute.png` solo muestra rice/jute, pero hay un tercer cultivo (pomegranate) sin cobertura antes.

### 4.4 Pares confundidos (`final_pares_confundidos_test.csv`)

- Contiene la agregación de **1 fold** (`seed=10`, `fold=4`, N=440). Coincide con el texto del reporte (`maize→cotton 3`, `rice→jute 2`, `jute→rice 2`, luego pares de 1), pero es sensible al fold; en `full` debe agregarse sobre los folds/semillas y actualizar el conteo/caption.

---

## 5. Verificación numérica de CSV maestros

### 5.1 `results/final_summary_mean_std.csv` (15 modelos, `n_runs=5` en `standard`)

Extracto de filas citadas en el reporte (formato `media ± std` en Test):

| Familia / Sistema | Accuracy Test | Macro F1 Test | Reglas activas | Parámetros | `uncovered_classes_mean` |
|---|---:|---:|---:|---:|---:|
| GA+ANFIS A | 0.9659 ± 0.0078 | 0.9655 ± 0.0080 | 28.8 ± 2.3 | 5,110.8 ± 407.5 | 0.0 |
| GA+ANFIS B | 0.9627 ± 0.0081 | 0.9625 ± 0.0078 | 44.2 ± 4.6 | 7,849.2 ± 813.4 | 0.0 |
| GA+ANFIS C | 0.9509 ± 0.0135 | 0.9506 ± 0.0139 | 71.4 ± 9.2 | 12,664.4 ± 1,615.4 | 0.0 |
| ANFIS sin GA A | 0.9186 ± 0.0129 | 0.9170 ± 0.0132 | 66 | 11,658 | 0.0 |
| ANFIS sin GA B | 0.9641 ± 0.0104 | 0.9638 ± 0.0106 | 110 | 19,430 | 0.0 |
| ANFIS sin GA C | 0.9705 ± 0.0032 | 0.9703 ± 0.0035 | 154 | 27,202 | 0.0 |
| FIS Puro A | 0.6964 ± 0.0108 | 0.6635 ± 0.0116 | 66 | 1,494 | 0.0 |
| FIS Puro B | 0.9341 ± 0.0048 | 0.9331 ± 0.0050 | 110 | 2,490 | 0.0 |
| FIS Puro C | 0.9445 ± 0.0060 | 0.9442 ± 0.0061 | 154 | 3,486 | 0.0 |
| GA+FIS A | 0.6114 ± 0.0182 | 0.5700 ± 0.0235 | 33 | 768 | 0.0 |
| GA+FIS B | 0.8418 ± 0.0159 | 0.8368 ± 0.0165 | 69.0 ± 8.2 | 1,588 ± 180 | 0.0 |
| GA+FIS C | 0.8682 ± 0.0357 | 0.8634 ± 0.0381 | 71.2 | 1,664 | 0.0 |
| Decision Tree | 0.9813 ± 0.0049 | 0.9812 ± 0.0049 | 34 hojas | 34 | — |
| GA+ANN | 0.9809 ± 0.0040 | 0.9809 ± 0.0040 | — | 4,866.8 ± 2,137.5 | — |
| MLP Base | 0.9546 ± 0.0109 | 0.9542 ± 0.0110 | — | 3,318 | — |

- `final_kfold_results_by_fold.csv`: 75 filas = 15 modelos × 5 folds; `n_runs=5` en el resumen.
- Reducciones de reglas: GA+ANFIS A `28.8/66` = 56.37 %; B `44.2/110` = **59.82 %** (no “superior al 60 %”); C `71.4/154` = 53.64 %; GA+FIS B 37.27 %.
- Deltas base→GA (`results/final_comparacion_directa_base_vs_ga.csv`): MLP Base→GA+ANN `ΔF1=+0.0267`; FIS Puro→GA+FIS empeora en A/B/C (`-0.0935/-0.0963/-0.0808`); ANFIS sin GA B→GA+ANFIS B `ΔF1=-0.0013` y `ΔAccuracy=-0.0014`.

### 5.2 `results/final_statistical_tests.csv`

- **7 pruebas Wilcoxon pareadas** (5 bloques): 6 con `p=0.0625` (`MLP Base vs GA+ANN`, `FIS Puro (A) vs GA+FIS (A)`, `ANFIS sin GA (A) vs GA+ANFIS (A)`, `FIS Puro (B) vs GA+FIS (B)`, `FIS Puro (C) vs GA+FIS (C)`, `ANFIS sin GA (C) vs GA+ANFIS (C)`) y 1 con `p=0.625` (`ANFIS sin GA (B) vs GA+ANFIS (B)`, estadístico 5.0). **Todas `significant_0.05=False`.**
- **Friedman global** (6 grupos: MLP Base, GA+ANN, FIS Puro B, GA+FIS B, ANFIS sin GA B, GA+ANFIS B): `statistic=22.7143`, `p=0.000383`, `significant_0.05=True`. Es la única prueba significativa.
- Con 5 bloques el p mínimo posible de Wilcoxon bilateral es 0.0625; en `full` con 25 bloques (5 folds × 5 semillas) la potencia aumenta, pero **no se puede afirmar hoy** significancia de las diferencias por Wilcoxon.

### 5.3 `results/final_pareto_front.csv` (12 filas; 4 sistemas/pesos no dominados)

Todas las filas son de `seed=10`, `fold=1` (no K-Fold). La bandera `pareto_optimal` se calcula en `add_pareto_flag` (`src/final_experiments.py:2307`) usando **`val_macro_f1`**, no Test.

| Sistema | Pesos | Reglas activas | Val Macro F1 | Test Macro F1 | Params | `pareto_optimal` |
|---|---|---:|---:|---:|---:|---|
| A | 0.90/0.05/0.05 | 37 | 0.9251 | 0.9306 | 6,554 | False |
| A | 0.75/0.15/0.10 | 37 | 0.9495 | 0.9654 | 6,554 | **True** |
| A | 0.60/0.25/0.15 | 29 | 0.9261 | 0.9330 | 5,146 | **True** |
| A | 0.50/0.35/0.15 | 24 | 0.8409 | 0.8762 | 4,266 | **True** |
| B | 0.90/0.05/0.05 | 103 | 0.9727 | 0.9585 | 18,198 | **True** |
| B | 0.75/0.15/0.10 | 46 | 0.9585 | 0.9467 | 8,166 | **True** |
| B | 0.60/0.25/0.15 | 37 | 0.8838 | 0.8468 | 6,582 | False |
| B | 0.50/0.35/0.15 | 31 | 0.9207 | 0.9172 | 5,526 | False |
| C | 0.90/0.05/0.05 | 83 | 0.9629 | 0.9608 | 14,706 | **True** |
| C | 0.75/0.15/0.10 | 59 | 0.9463 | 0.9499 | 10,482 | False |
| C | 0.60/0.25/0.15 | 46 | 0.8843 | 0.8716 | 8,194 | False |
| C | 0.50/0.35/0.15 | 46 | 0.8843 | 0.8716 | 8,194 | False |

- `plot_pareto_abc` (`src/final_figures.py`) grafica `active_rules` vs `val_macro_f1` (eje Y “Macro F1 en Validation”). Los captions/textos que dicen “Macro F1 en Test” son incorrectos; corregir texto y eje o recalcular/renombrar sin cambiar la lógica de selección (que debe seguir siendo Validation).
- La frase “no existe otro modelo que mejore simultáneamente la precisión y reduzca reglas” aplica dentro del conjunto de 12 puntos evaluados (single fold/seed), no al espacio completo de modelos.

### 5.4 `results/final_rule_ablation_report.csv`

- 144 filas: A=33, B=44, C=67 (reglas activas del run de referencia; `seed=10`, `fold=1`).
- Categorías: `Marginal/Redundante`=69, `Moderada`=40, `Crítica`=35.
- Máximos `delta_f1` por sistema: **A**: regla 60 (`rice`) = `0.101294`; **B**: regla 15 (`chickpea`) = `0.063547`; **C**: regla 74 (`lentil`) = `0.063194`. Todos categoría `Crítica`.
- Filas `Marginal/Redundante` con `delta_f1` no nulo: A 8/16, B 3/15, C 5/38; mínimo A `-0.004685`. Por tanto, **“el resto ΔF1 = 0.0000 (redundantes)” es falso**; la categoría `Marginal` agrupa deltas pequeños no nulos y la magnitud de las críticas es variable (≈0.063 en B/C pero hasta 0.101 en A).

### 5.5 Auditoría por cultivo y falsas alarmas (1 fold)

- `final_auditoria_aciertos_fallas_por_cultivo.csv` (66 filas; `n_folds_evaluated=1`): modelos `ANFIS sin GA B`, `FIS Puro B`, `GA+ANFIS B`. Recall pomegranate: FIS Puro B `0.95`, ANFIS sin GA B `1.0`, GA+ANFIS B `1.0` → **no** “rendimiento perfecto en las tres familias”. Rice: `0.9 / 0.95 / 0.9`; jute: `1.0 / 0.75 / 0.9`.
- `final_falsas_alarmas_por_cultivo.csv` (66 filas; `n_folds_evaluated=1`): top FP: ANFIS sin GA B `rice 5.0`, `banana 2.0`, `jute 2.0`; FIS Puro B `blackgram 6.0`, `jute 5.0`, `cotton 4.0`; GA+ANFIS B `cotton 3.0`, `jute 3.0`, `lentil 2.0`.

---

## 6. Triage de `docs/15_curaduria_figuras_reporte.md`

### 6.1 Obsoleto vs vigente

| Bloqueo/sección de `docs/15` | Situación actual | Veredicto |
|---|---|---|
| §5.1 “19 rutas de imagen rotas” (51 citadas, solo 32 existen) | Se refería al antiguo `Reporte Tecnico Final.md` (inexistente). El `.tex` actual tiene 21 `\includegraphics`, 21 rutas únicas y **todas existen** desde `reporte/`. | **OBSOLETO** — actualizar o eliminar. |
| §5.2 “secciones duplicadas” (`3.6` duplicada, `3.10`–`3.13` duplicadas) | `seccion3_resultados.tex` no tiene secciones ni `\label` duplicados; el `.tex` está dividido en 7 archivos de sección. | **OBSOLETO** — actualizar. |
| §5.3 modo de ejecución (`standard` vs `full`) | Sigue vigente: el reporte no debe atribuir cifras `standard` a `full`. | **VIGENTE** — reforzar. |
| §5.4 captions multi-semilla | Sigue vigente para `final_ga_convergence_multiseed.png` y textos “por semilla”. | **VIGENTE** — corregir caption o ejecutar `full`. |
| §5.5 peso de figuras | Sigue vigente: `final_umbrales_comparativos_top_variables.png` = 1,924,004 B (4170×3039), `final_umbrales_comparativos.png` = 2,021,648 B (4172×3043), `final_mfs_asymmetric_reconfig_ABC.png` = 976,351 B (2273×1624). | **VIGENTE** — redimensionar/re-exportar. |

### 6.2 Cifras erróneas o desactualizadas en `docs/15`

- Peso de `figures/final/`: dice 7.47 MB; el total real es **7,832,428 B** (≈7.47 MiB / 7.83 MB decimal). Aclarar unidad.
- F11 (`final_rule_ablation_importance.png`): dice “Reglas críticas caen ΔF1 ≈ 0.030 (p. ej. banana); resto ΔF1 = 0.0000”. Real: máximo global A `0.101294` (rice, R#60); B `0.063547` (chickpea, R#15); C `0.063194` (lentil, R#74); las marginales tienen deltas pequeños no nulos. **Corregir tabla de curaduría.**
- F16 (`final_aciertos_por_cultivo_fis_vs_anfis.png`): dice “pomegranate 1.0000 en las tres familias”. Falso en el CSV de auditoría: FIS Puro B = `0.95` (además es 1 fold). **Corregir caption/figura o eliminar.**
- F18 (`final_umbrales_comparativos_top_variables.png`): 1.88 MB y 4170×3039; además el CSV fuente tiene `n_folds_evaluated=1` (un solo fold). **Redimensionar y etiquetar 1 fold** o dejar fuera de figuras principales.
- F5/F6/F7/F8/F10/F13: las métricas citadas en `docs/15` coinciden con los CSV, pero F6/F7 mezclan el estudio de caso de cobertura (Avance 2, partición fija) con K-Fold; F8 (Pareto) es fold 1 seed 10; F10/F12/F13/F14/F15/F17 también dependen de 1 fold o 1 semilla.

### 6.3 Inventario real del `.tex` actual

- `Reporte Tecnico Final.tex` + 7 secciones; **21 `\includegraphics`** (20 en `seccion3`, 1 en `seccion2`), 21 rutas únicas; todas resuelven desde `reporte/`.
- Procedencia: 15 figuras de `figures/final/`, 4 de `figures/avance1/` (`eda_balance`, `baseline_f1`, `eda_correlacion`, `eda_perfil_cultivos`), 2 de `figures/avance2/` (`avance2_comparativa_consolidada`, `avance2_fis_kmeans_all_crops`).
- `figures/final/` contiene 20 PNG (7,832,428 B) y **5 remanentes no citados**: `final_aciertos_cultivo.png`, `final_confusion_matrix.png`, `final_falsas_alarmas.png`, `final_permutation_importance.png`, `final_umbrales_comparativos.png`; no deben citarse.
- Tablas: 6 entornos `table` en `seccion3` + 1 en `seccion2`; sin labels duplicados. 20 figuras en `seccion3` + 1 en `seccion2`.

---

## 7. Matriz de discrepancias del reporte actual (`Reporte Tecnico Final.tex`)

Severidad: **A** = corrige antes de publicar (bloqueante de coherencia), **B** = corrección importante, **C** = presentación/claridad.

| ID | Ubicación | Afirmación actual | Evidencia real | Sev. | Corrección requerida |
|---|---|---|---|---|---|
| D1 | Abstract (`Reporte Tecnico Final.tex`) | “pruebas estadísticas no paramétricas (Wilcoxon y Friedman) que validan la significancia de las diferencias” | 7/7 Wilcoxon `significant_0.05=False` (6 con p=0.0625, 1 con p=0.625); solo Friedman p=0.000383 | **A** | Decir que Friedman detecta diferencias globales y que Wilcoxon no alcanza 0.05 con 5 bloques; no afirmar validación general. |
| D2 | Abstract y `seccion1`/`seccion2` | “semilla fija 42” como si fuera semilla experimental | `split_seed=42` (partición K-Fold); semilla experimental `seed=10` en `standard` | **B** | Distinguir “semilla de partición 42” y “semilla experimental 10” (o 5 semillas en `full`). |
| D3 | `seccion3_resultados.tex:9` | `--mode full` “tomaría entre 8 y 12 horas en CPU” | Estimación ≥ ~16.6 h (runs principales) / ~17.9 h con Pareto, sin overhead de auditoría | **A** | Actualizar presupuesto; declarar overhead de auditoría no medido hasta smoke test. |
| D4 | `seccion3_resultados.tex:9` y `seccion2` | Mezcla de “pendiente” con “documentado como trabajo futuro” y modo `standard` | `README`/`docs/14` prometen CLI inexistente; `full` no ejecutado | **B** | Unificar narrativa: `standard` = resultados actuales; `full` = siguiente corrida bloqueada hasta restaurar CLI. |
| D5 | `seccion3_resultados.tex:52` | “reducción estructural superior al 60 %” para GA+ANFIS B | `110 → 44.2` = **59.82 %** | **B** | Cambiar a “casi 60 % (59.82 %)” o “≈59.8 %”. |
| D6 | `seccion3_resultados.tex:174,184` | “Sistema B resultó superior ... y al Sistema C (0.9700 con 154 reglas) en ... ANFIS sin GA” | C = `0.9703 ± 0.0035` > B = `0.9638 ± 0.0106`; además el párrafo está en FIS Puro, no ANFIS | **A** | Mover la comparación a ANFIS sin GA y reconocer C > B; corregir cifra 0.9700→0.9703. |
| D7 | `seccion3_resultados.tex:189` | “El Sistema B presentó el mejor desempeño entre los tres en la entrega final” y “C ... 0.9700 ... ligeramente superior” | C = 0.9703 ± 0.0035 > B = 0.9638 ± 0.0106 | **A** | Corregir a C mejor en F1 medio (aunque con más reglas/parámetros); eliminar contradicción interna. |
| D8 | `seccion3_resultados.tex` Tabla `tab:comparativa-final` | Accuracy de GA+ANFIS A y ANFIS sin GA C mostradas como `$-$` | Existen en `final_summary_mean_std.csv`: GA+ANFIS A `0.9659 ± 0.0078`; ANFIS sin GA C `0.9705 ± 0.0032` | **B** | Rellenar ambos valores. |
| D9 | `seccion3_resultados.tex:248` caption `fig:rule-ablation` | “críticas caen ΔF1 ≈ 0.063 ... resto ΔF1 = 0.0000” | A max 0.101294; B 0.063547; C 0.063194; marginales con deltas no nulos (A 8/16, B 3/15, C 5/38); además 1 fold | **A** | Reescribir caption con rango 0.063–0.101 (críticas) y aclarar marginales ≈0 no exactamente 0; indicar seed/fold de referencia. |
| D10 | `seccion3_resultados.tex:255,260,264` y `seccion4_discusion.tex:11` | “precisión (Macro F1 en Test)” y “no existe otro modelo ...” | `final_pareto_front.csv`: `pareto_optimal` calculado con `val_macro_f1`; 12 puntos de fold 1/seed 10; B 0.75: val 0.9585, test 0.9467 | **A** | Cambiar eje/caption/texto a Validation y aclarar que es fold 1/seed 10 y que la dominancia es solo entre los puntos evaluados. |
| D11 | `seccion3_resultados.tex:213` §GA+FIS | “su desempeño predictivo es significativamente inferior” | No hay prueba de significancia para GA+FIS; solo Wilcoxon para 7 pares predefinidos | **B** | Cambiar “significativamente” por “es inferior en media” o añadir prueba. |
| D12 | `seccion3_resultados.tex:325` §Reconfiguración de MFs | “manteniendo o mejorando la precisión con menos reglas” (A/B/C) | A mejora (`0.9170→0.9655`); B pierde (`0.9638→0.9625` F1; `0.9641→0.9627` Acc); C pierde (`0.9703→0.9506` F1; `0.9705→0.9509` Acc) | **A** | Decir que A mejora y B/C reducen reglas con pérdida menor (B) o apreciable (C). |
| D13 | `seccion3_resultados.tex:386` §Explicabilidad | “pomegranate alcanza rendimiento perfecto en las tres familias” | `final_auditoria...csv`: FIS Puro B recall `0.95`; ANFIS B y GA+ANFIS B `1.0`; 1 fold | **A** | Corregir a “ANFIS/GA+ANFIS 1.0 y FIS Puro B 0.95 (1 fold)”. |
| D14 | `seccion3_resultados.tex:353-354` caption `fig:ga-convergence` y fig `final_ga_convergence_multiseed` | Nombre/caption sugiere múltiples semillas | `standard` solo `seed=10`; el archivo se llama `..._multiseed` | **B** | Etiquetar “semilla 10” (o renombrar figura al regenerar en `full`); no usar “multiseed” en `standard`. |
| D15 | `seccion3_resultados.tex:57` caption `fig:multimetric-tradeoff` | “Macro F1 mejora de 0.9720 a 0.9771 al garantizar cobertura de clases” | Esa mejora es del `Coverage Ablation` (Avance 2, partición fija); la figura multimétrica usa `summary` K-Fold | **A** | Separar caption de la figura K-Fold; mover la cifra de cobertura a la figura/estudio de cobertura con su alcance. |
| D16 | `seccion3_resultados.tex:19` caption `fig:kfold-boxplot` | “Boxplot ... distribución ... en cada una de las 5 divisiones” | `plot_kfold_boxplot` calcula media y barra de std agrupada por familia/modelo, no un boxplot de 5 folds | **B** | Ajustar caption a “media de Macro F1 en Test con barra de desviación estándar (K-Fold 5)” o generar un boxplot real si se desea. |
| D17 | `seccion3_resultados.tex:64` caption `fig:class-coverage` | “yute, granada y arroz recuperan reglas activas (de 3 cultivos sin cobertura a 0)” sin contexto | Coverage Ablation usa `avance2_ga_state.npz`, seed 42, fold 0; figura solo muestra rice/jute | **B** | Etiquetar partición fija Avance 2; mencionar pomegranate (tercer cultivo) aunque no esté en la figura. |
| D18 | `seccion3_resultados.tex:260` caption `fig:pareto-front` | “Los puntos ... frontera superior izquierda ... soluciones no dominadas” | El eje Y es Validation F1; la frontera se calcula entre 12 puntos | **A** | Alinear caption con Validation y aclarar el conjunto evaluado. |
| D19 | `seccion3_resultados.tex` §Modelos Base / ANN / Avance 2 | Tablas presentadas junto a resultados K-Fold sin remarcar partición | Baseline/ANN/Avance2 provienen de partición fija 60/20/20 (Avance 1/2); K-Fold es la entrega final | **B** | Añadir encabezado/caption “partición fija 60/20/20 (no comparable directamente con K-Fold)”. |
| D20 | `seccion3_resultados.tex` §Evolución GA | “mejora de aproximadamente 0.027 puntos en Macro F1” | `MLP Base 0.9542 → GA+ANN 0.9809 = +0.0267` (K-Fold) | **C** | Precisar modelos comparados y que es K-Fold. |
| D21 | `seccion4_discusion.tex` | Compara Random Forest `0.9977` (Avance 2, partición fija) contra GA+ANFIS B `0.9625` (K-Fold) | Protocolos distintos; en K-Fold los mejores son DT `0.9812`, GA+ANN `0.9809`, ANFIS sin GA C `0.9703`, GA+ANFIS A `0.9655`, B `0.9625` | **A** | No comparar cruzando protocolos; si se cita RF, marcarlo como referencia de Avance 2 y comparar solo contra K-Fold. |
| D22 | `seccion4_discusion.tex` | “el mejor modelo neuro-difuso (GA+ANFIS Sistema B con Macro F1 0.9625)” | GA+ANFIS A `0.9655` > B `0.9625`; ANFIS sin GA C `0.9703` > B; A también tiene menos reglas (28.8 vs 44.2) y parámetros (5,111 vs 7,849) | **A** | Redefinir “mejor” (si es trade-off, usar criterio explícito) o reconocer que B no domina a A ni a ANFIS C. |
| D23 | `seccion4_discusion.tex` §H1 | “El sistema GA+ANFIS B cumple plenamente ... perdiendo menos del 2 % en Macro F1” y “0 clases sin cobertura en todos los folds” | H1 se cumple en media para B (`59.82 %` poda; `-0.13 pp` F1), pero solo 1 semilla/5 folds `standard` y Wilcoxon no significativo; `uncovered_classes_mean=0` en resumen | **B** | Mantener el cumplimiento numérico pero aclarar alcance (1 semilla, 5 folds) y que A mejora F1 mientras poda 56.37 %; la cobertura 0 se sostiene en el resumen K-Fold. |
| D24 | `seccion4_discusion.tex` §Auditoría | “Techo del problema (1-NN): 0.9864” y “equivalencia en frío ... 0.0000003” | Provienen de `docs/10`/`docs/11` (Avance 2, partición fija); no hay artefacto `results/final_*` que los respalde | **A** | Citar procedencia explícita (Avance 2) o recalcular bajo K-Fold y guardar CSV; no presentarlos como evidencia K-Fold. |
| D25 | `seccion4_discusion.tex` §Auditoría | Presenta cinco pruebas como demostración de “no fuga” | La fidelidad/duplicados/Balance son verificaciones de protocolo; 1-NN y frialdad no están en artefactos finales | **B** | Rebautizar como “controles de integridad y cordura” y conservar el argumento anti-fuga en el diseño K-Fold + scaler solo Train. |
| D26 | `seccion4_discusion.tex` §Sobreajuste C | Explica caída de GA+ANFIS C por sobreajuste/search 255 genes | Hipótesis plausible, no contrastada directamente; además ANFIS sin GA C es el mejor ANFIS sin GA (`0.9703`) | **C** | Formular como hipótesis (“puede deberse a...”) y no como hecho demostrado. |
| D27 | `seccion1_introduccion.tex` §Hipótesis | Usa cifras de modo rápido `59 % (110→45)` y Avance 2 `61 % (110→43)` con `-1.4` puntos F1 | Son resultados históricos de Avance 1/2 (`docs/`); no de `results/final_*` | **C** | Etiquetar como antecedente/histórico y no como resultado de la entrega final; enlazar a `docs/11`/`avance2_consolidado.csv`. |
| D28 | `README.md:84`, `docs/*` | “`--mode full` ... está implementado y disponible” y comandos de ejecución | CLI ausente en `HEAD`; no ejecutado | **A** | Restaurar CLI/probar y actualizar docs; mientras tanto marcar `full` como pendiente/bloqueado. |

---

## 8. Selección curada de figuras y tablas maestras para el paper

> **Condición:** esta selección está pensada para el estado `full` con 5 semillas × 5 folds y módulos de auditoría multi-fold. Si finalmente se publica con `standard`, debe mantenerse la etiqueta de 1 semilla y 1 fold en los artefactos de auditoría; las figuras de módulos con 1 fold no deben presentarse como multi-fold.

### 8.1 Figuras principales (8 máximo)

| # | Figura (ruta en `figures/final/`) | Qué debe mostrar | Fuente de datos | Requisito/estado | Peso/legibilidad |
|---|---|---|---|---|---|
| F1 | `final_kfold_boxplot_f1.png` | Comparativa central de los 15 modelos en Test (media ± std, K-Fold) | `results/final_summary_mean_std.csv` (vía `runs_df`) | **OK** en `standard`; en `full` recalcular con 25 runs/modelo | 106 KB, 1569×1003; mantener; corregir caption “media ± std” (no boxplot). Considerar renombrar en texto, no el archivo. |
| F2 | `final_pareto_front_ABC.png` | Frente de Pareto: reglas activas vs Macro F1 **Validation** (12 puntos A/B/C) | `results/final_pareto_front.csv` | **OK** pero etiquetar fold 1/seed 10 y Validation; en `full` sigue siendo 12 puntos (mismo fold/seed) | 106 KB, 1478×901; re-exportar con eje Y “Validation” si el código no lo muestra. |
| F3 | `final_class_coverage_rice_jute.png` | Estudio de caso de reparación de cobertura (rice/jute/pomegranate) | `Coverage Ablation` en `final_runs_*.json` (Avance 2, seed 42, fold 0) | **OK** pero etiquetar “partición fija Avance 2”; en `full` no es K-Fold | 129 KB, 2172×1202; mantener; considerar añadir pomegranate si se regenera. |
| F4 | `final_rule_pruning_heatmap_22xK.png` | Poda selectiva de reglas 22 cultivos × K prototipos | `Rule Ablation & Diagnostics` / `pruning_grids` (referencia seed 10 fold 1) | **OK** con nota de 1 fold/seed; no crece con `full` SALVO cambio de código | 121 KB, 1979×1192; legible. |
| F5 | `final_rule_ablation_importance.png` | Importancia por ablación leave-one-rule-out (críticas vs marginales) | `results/final_rule_ablation_report.csv` | **OK** con caption corregido; sigue siendo 1 fold/seed | 160 KB, 1598×1428; mantener. |
| F6 | `final_mfs_asymmetric_reconfig_ABC.png` | Reconfiguración asimétrica de MFs A/B/C | `Rule Ablation & Diagnostics` (`mfs_comparison`) | **Reducir peso**; etiquetar 1 fold | 976 KB, 2273×1624; re-exportar a ~1500–1600 px de ancho o dpi menor para bajar a <300 KB sin perder legibilidad. |
| F7 | `final_anfis_pygad_confusion_matrix.png` | Matriz de confusión 22×22 de GA+ANFIS B | Módulo 5; en `full` debe agregar folds/semillas | `standard`: 1 fold/seed; **en `full` verificar que agrega (N=…) y que el título no miente** | 275 KB, 3310×2957; reducir a ~1600 px para PDF. |
| F8 | `final_comparativa_permutation_importance.png` | Importancia de variables por familia (comparativa XAI) | Módulo 2; `full` debe agregar folds/semillas | `standard`: `n_folds_evaluated=1`; **en `full` verificar `n_folds_evaluated=25`** | 184 KB, 3565×2072; reducir a ~1600 px. |

**Figuras suplementarias/opcionales (no en el núcleo de 8):**
- `final_f1_vs_params_log.png` (100 KB; OK para trade-off F1/parámetros; K-Fold).
- `final_multimetric_tradeoff_ABC.png` (115 KB; K-Fold; usarla solo con caption correcto, sin mezclar cobertura).
- `final_learning_curves_base_vs_ga.png` (167 KB; curvas K-Fold; verificar que la fuente sea la misma).
- `final_ga_convergence_multiseed.png` (120 KB; en `standard` es 1 semilla; etiquetar “semilla 10” o usar en `full`).
- `final_aciertos_por_cultivo_fis_vs_anfis.png` y `final_falsas_alarmas_por_cultivo.png` (módulo 3/5; actualmente 1 fold; usar solo si `full` agrega y se corrige el caption de pomegranate/top FP).
- `final_umbrales_comparativos_top_variables.png`: **excluir** mientras pese 1.92 MB y tenga 1 fold; si se incluye, re-exportar a ~1600 px (~<300 KB) y con `n_folds_evaluated` actualizado.
- Figuras de Avance 1/2 (`eda_*`, `baseline_f1`, `avance2_comparativa_consolidada`, `avance2_fis_kmeans_all_crops`): contexto histórico/EDA; pueden quedar en metodología o anexo, no en el núcleo de resultados K-Fold.
- **No citar nunca** las 5 remanentes de `figures/final/`: `final_aciertos_cultivo.png`, `final_confusion_matrix.png`, `final_falsas_alarmas.png`, `final_permutation_importance.png`, `final_umbrales_comparativos.png`.

**Regla de peso:** intentar que la suma de las 8 figuras principales sea ≤ 1.5–2.0 MB en el PDF; re-exportar las de >300 KB o >1600 px de ancho (`mfs_asymmetric`, `confusion_matrix`, `permutation_importance`, `falsas_alarmas_por_cultivo`, `umbrales`). No borrar archivos originales sin autorización; si se generan versiones optimizadas, guardar como `*_report.png` o regenerar con parámetros de `savefig` más bajos y documentar el cambio.

### 8.2 Tablas maestras (3)

#### Tabla M1 — Comparativa maestra de modelos (K-Fold)

- **Fuente:** `results/final_summary_mean_std.csv` (generada por `build_artifacts` + `src/master_table.py`).
- **Filas:** 15 modelos (una por `family`+`system`).
- **Columnas exactas sugeridas:** `family`, `system`, `n_runs` (5 en `standard`, 25 en `full`), `test_accuracy_mean`, `test_accuracy_std`, `test_macro_f1_mean`, `test_macro_f1_std`, `active_rules_mean`, `active_rules_std`, `trainable_params_mean`, `trainable_params_std`, `uncovered_classes_mean`.
- **Notas:** rellenar `test_accuracy` de GA+ANFIS A y ANFIS sin GA C (hoy `$-$` en el `.tex`); separar en el texto las filas Avance 2 de las K-Fold; no usar `best_test_macro_f1` como si fuera la media.

#### Tabla M2 — Evidencia de compromiso y significancia (dos paneles)

- **Panel A — Frente de Pareto** (`results/final_pareto_front.csv`): `system`, `weights`, `seed`, `fold`, `active_rules`, `val_macro_f1`, `test_macro_f1`, `trainable_params`, `pareto_optimal`. Mostrar las 12 filas o al menos las 4 con `pareto_optimal=True` y `fold=1`/`seed=10`; titular como Validation (no Test).
- **Panel B — Pruebas estadísticas** (`results/final_statistical_tests.csv`): `test`, `comparison`, `n_blocks`, `statistic`, `p_value`, `significant_0.05` (7 Wilcoxon + Friedman). En `full` esperar `n_blocks=25`; si se mantiene `standard`, `n_blocks=5`.
- **Notas:** debe quedar explícito que Wilcoxon no alcanza 0.05 y Friedman sí; no titular “diferencias significativas” en plural sin ese matiz.

#### Tabla M3 — Criticidad de reglas (ablación leave-one-rule-out)

- **Fuente:** `results/final_rule_ablation_report.csv` (144 filas en `standard`; 1 fold/seed de referencia).
- **Agregación sugerida (9 filas):** por `system` × `impact_category` (`Crítica`, `Moderada`, `Marginal/Redundante`): `n_reglas`, `delta_f1_mean`, `delta_f1_min`, `delta_f1_max`, `top_rule_id`, `top_crop`, `top_delta_f1`.
- **Notas:** incluir una nota de que `Marginal/Redundante` no implica `delta_f1=0` exacto y que la ablación es de 1 fold/seed salvo que se amplíe el código.

**Tabla opcional (si se permite una cuarta o como anexo):** comparación directa base vs GA (`results/final_comparacion_directa_base_vs_ga.csv`) con `comparacion`, `f1_base`, `f1_ga`, `delta_f1`, `accuracy_base`, `accuracy_ga`, `delta_accuracy`, `reglas_base`, `reglas_ga`, `poda_pct`, `tp_base`, `tp_ga`.

---

## 9. Plan de corrección para desbloquear

> No ejecutar nada de esto sin autorización explícita del usuario; aquí queda el orden recomendado y los criterios de verificación.

### P0 — Bloqueantes técnicos (sin esto no hay `full` confiable)

1. **Restaurar CLI o añadir `main`/`argparse` equivalente.**
   - Opción A: recuperar `git show 7370bd0^:run_final_experiments.py > run_final_experiments.py` y revisar que cubra los flags actuales (`--mode`, `--tag`, `--force`, overrides de folds/seeds/pop/gen/epochs/weights/`lambda_cov`).
   - Opción B: añadir `main()` con `argparse` en `src/final_experiments.py` y un wrapper `run_final_experiments.py`.
   - Verificar `--help` y actualizar `README.md`/`docs/07`/`docs/14`/`seccion3` (dejar de prometer un comando inexistente).
2. **Verificar entorno con `torch` y persistencia de cromosomas (smoke test, no `full`).**
   - Instalar/sincronizar entorno (`uv`) y comprobar `import torch`.
   - Ejecutar un smoke test corto (`--mode fast --folds 2 --tag smoke` o equivalente) y verificar en `results/final_runs_final_smoke.json` que GA+ANFIS/GA+FIS guardan `best_centers/best_sigmas/best_mask` y GA+ANN guarda hiperparámetros.
   - Verificar que `load_ga_chromosomes_from_checkpoint(tag="smoke")` devuelve >1 `(fold, seed)` con cromosomas completos y que `build_artifacts` agrega módulos con `n_folds_evaluated>1` cuando hay múltiples folds/semillas.
   - Medir el overhead de los módulos 2–5 en el smoke test para recalcular el presupuesto de `full`.
3. **Probar reanudación del checkpoint.** Interrumpir deliberadamente un smoke test y relanzarlo con el mismo `tag` para confirmar que no repite runs y que valida `config`.
4. **Decidir estrategia de artefactos `standard`.**
   - Recomendado: regenerar `standard` con `HEAD` (mismo `tag=final_standard` o una copia) para que el JSON incluya cromosomas por run y luego volver a generar módulos 2–5 con el máximo de folds/semillas que permita `standard` (idealmente 5 folds; con 1 semilla serán 5 pares, no 25).
   - Alternativa si no se regenera: documentar explícitamente que los módulos 2–5 de `standard` son de 1 fold/seed y no presentarlos como multi-fold.
5. **Tag-scopear o endurecer `final_best_chromosomes.json`.** Evitar que un ganador global de un tag contamine otro; verificar en `load_ga_chromosomes_from_checkpoint` que `(fold, seed, system)` se resuelve con datos del tag actual o del checkpoint actual.
6. **Recalcular presupuesto y actualizar `seccion3_resultados.tex:9`**: mínimo ~16.6–17.9 h + overhead medido de auditoría; actualizar estimación y no prometer 8–12 h.

### P1 — Coherencia del reporte (corregir antes de publicar)

- Aplicar todas las correcciones **A/B** de la matriz §7, en especial:
  - Abstract: distinguir split seed 42 vs semilla 10/5 semillas; no afirmar significancia de Wilcoxon.
  - Sección 3: corregir cifras C/ANFIS (`0.9703`), rellenar Accuracy faltante, corregir “superior al 60 %”, caption de ablación, Pareto en Validation, `mfs_reconfig`, pomegranate, cobertura (Avance 2), caption multimetric, caption boxplot.
  - Sección 4: no comparar Random Forest (Avance 2) contra GA+ANFIS B (K-Fold); no llamar a B “mejor neuro-difuso” sin criterio; aclarar H1 y alcance 1 semilla; dar procedencia de 1-NN y equivalencia en frío o recalcular en K-Fold; suavizar hipótesis de sobreajuste C.
  - Sección 2: unificar semilla de partición vs experimental y estado de `full`.
- Corregir `README.md`, `docs/07`, `docs/14`, `docs/15` para reflejar el estado real y las cifras verificadas (especialmente F11/F16 y pesos/unidades).

### P2 — Figuras, tablas y entrega

- Corregir/redimensionar figuras pesadas y regenerar las que dependan de módulos multi-fold (`confusion_matrix`, `permutation_importance`, `falsas_alarmas`, `aciertos_por_cultivo`, `umbrales_top_variables`) tras la corrida `full`.
- Eliminar del `.tex` las figuras/captions que no aporten o que sigan siendo de 1 fold sin etiquetar; no borrar archivos originales sin autorización (mover a una carpeta de legado o dejar sin citar).
- Revisar `figures/final/` para las 5 remanentes no citadas; no incorporarlas.
- Compilar el PDF en `reporte/` y verificar 0 errores de rutas/referencias.

### P3 — Ejecución `full` y validación posterior (solo con autorización)

1. Smoke test y medición de overhead (§P0.2).
2. `--mode full --tag full` (idealmente en sesión persistente/`tmux`/`nohup` por >17 h + overhead); confirmar checkpoint y reanudación.
3. Validaciones post-run:
   - `results/final_runs_full.json`: `config.mode="full"`, `seeds=[10,20,30,40,50]`, `n_splits=5`, total esperado **389** runs (375 principales + 12 Pareto + 1 Coverage + 1 Rule Ablation).
   - Cada run GA+ANFIS/GA+FIS tiene `best_centers/best_sigmas/best_mask`; GA+ANN tiene hiperparámetros.
   - `results/final_summary_mean_std.csv`: 15 filas, `n_runs=25` en cada modelo principal (o el conteo real según `full`).
   - `results/final_statistical_tests.csv`: Wilcoxon con `n_blocks=25` (recalcular significancia; no asumir resultados).
   - Módulos 2–5: `n_folds_evaluated` esperado >1 (idealmente 25); documentar el número real.
   - `results/final_rule_ablation_report.csv` y Coverage Ablation: confirmar si siguen siendo 1 fold/partición fija y etiquetarlo.
   - `results/final_best_chromosomes.json`: verificar que no mezcla tags y que contiene los ganadores de `full`.
4. Reemplazar/actualizar las cifras del reporte y regenerar figuras; recompilar PDF.

---

## 10. Criterios de aceptación para pasar de **BLOQUEADO** a **APROBADO**

- [ ] CLI `--mode full` presente, versionado y probado con smoke test; documentación y `README` coherentes con los comandos reales.
- [ ] Entorno con `torch` verificado; persistencia de cromosomas por `(fold, seed, system)` comprobada.
- [ ] Presupuesto `full` actualizado con overhead de auditoría medido; reanudación de checkpoint probada.
- [ ] Decisión explícita sobre `standard`: regenerado con `HEAD` o etiquetado transparentemente como 1 fold/seed en módulos 2–5.
- [ ] `full` ejecutado con 389 runs (o justificación documentada de diferencias), con métricas/artefactos consistentes; `n_folds_evaluated` de módulos reportado con veracidad.
- [ ] Matriz de discrepancias §7 resuelta (al menos todas las **A** y **B**); sin afirmaciones que contradigan los CSV.
- [ ] Selección de figuras/tablas aplicada; figuras pesadas optimizadas; sin rutas rotas ni figuras remanentes citadas; PDF compilado sin errores.
- [ ] Revisión final de `final_statistical_tests.csv` en `full`: conclusiones redactadas acordes al nuevo p-valor (no copiar conclusión de `standard`).

---

## 11. Veredicto final

> **BLOQUEADO**
>
> Motivos bloqueantes:
> 1. `run_final_experiments.py` ausente en `HEAD` (el comando `--mode full` no existe).
> 2. `standard` publicado sin cromosomas por run; módulos de auditoría con `n_folds_evaluated=1` y captions que sugieren 5 folds/multi-semilla.
> 3. Estimación de tiempo de `full` (≥16.6–17.9 h + overhead no medido) contradice las 8–12 h del reporte; reanudación no probada end-to-end.
> 4. Reporte con afirmaciones numéricas/captions que contradicen los CSV (significancia Wilcoxon, C/ANFIS, “superior al 60 %”, Pareto en Test vs Validation, ablación, pomegranate, comparación cruzada Avance 2 vs K-Fold, entre otras).
>
> El protocolo anti-fuga y la estructura del `.tex` están sanos; los bloqueos son de **ejecutabilidad, reproducibilidad y coherencia editorial**, no de fuga de datos demostrada.

---

## Anexo A — Comandos de verificación de solo lectura (no ejecutados)

```bash
git status --short
git log --oneline -8
git show 7370bd0^:run_final_experiments.py | head -60   # CLI recuperable
grep -n "def standard\|def full" -A45 src/final_experiments.py
python3 - <<'PY'
import json
d=json.load(open('results/final_runs_final_standard.json'))
print(len(d['runs']), d['config']['seeds'], d['config']['n_splits'])
PY
python3 - <<'PY'
import csv, collections
for fn in ['final_auditoria_aciertos_fallas_por_cultivo.csv','final_comparativa_permutation_importance.csv','final_falsas_alarmas_por_cultivo.csv','final_umbrales_fisicos_sin_vs_con_ga.csv']:
    rows=list(csv.DictReader(open('results/'+fn)))
    print(fn, len(rows), collections.Counter(r['n_folds_evaluated'] for r in rows))
PY
# Verificación de rutas del .tex (desde reporte/)
grep -ho 'includegraphics\[[^]]*\]{[^}]*}' reporte/src/secciones/*.tex | sed -E 's/.*\{(.*)\}/\1/'
```

## Anexo B — Archivos y líneas relevantes

- `src/data_loader.py`: K-Fold estratificado, scaler solo Train.
- `src/final_experiments.py:138-192` (`ExperimentConfig`), `:1257` y `:1052` (campos de cromosomas), `:1569` (hilos), `:1661-1712` (Pareto/coverage/ablation), `:2180-2233` (`export_best_chromosomes`), `:2307` (`add_pareto_flag` con `val_macro_f1`), `:2522-2543`, `:2600-2740` (módulos 2–5 y reconstrucción).
- `src/final_audit.py:405-503` (`load_ga_chromosomes_from_checkpoint`), `:553+` (`build_master_summary_table`).
- `src/final_figures.py`: `plot_kfold_boxplot`, `plot_pareto_abc`, `plot_multimetric_tradeoff_abc`, `plot_mfs_asymmetric_reconfig_abc`, `plot_unified_thresholds_comparison`, etc.
- `results/final_runs_final_standard.json` (89 runs, `seed=10`), `final_summary_mean_std.csv`, `final_statistical_tests.csv`, `final_pareto_front.csv`, `final_rule_ablation_report.csv`, `final_auditoria_aciertos_fallas_por_cultivo.csv`, `final_falsas_alarmas_por_cultivo.csv`, `final_comparativa_permutation_importance.csv`, `final_umbrales_fisicos_sin_vs_con_ga.csv`, `final_pares_confundidos_test.csv`, `final_best_chromosomes.json`.
- `reporte/src/Reporte Tecnico Final.tex`, `reporte/src/secciones/seccion1..7*.tex`.
- `docs/15_curaduria_figuras_reporte.md`, `docs/14_entrega_final_kfold_auditoria.md`, `README.md`.
