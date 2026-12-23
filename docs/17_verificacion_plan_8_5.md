# 17. Verificación del Plan de Revisión COMIA 2027 (6.8 → ≥8.5/10)

**Fecha:** 2026-12-23  
**Repositorio:** `/home/m4r10/Documents/projects/neuro-fuzzy-croop`  
**Objetivo:** recuperación integral tras dos agentes previos, cierre de la serie Iris (`7.1 in` + `4.8 in` LLNCS), actualización completa de `Articulo/` y compilación limpia bajo doble ciego.

## 1. Integridad de archivos protegidos

Hashes SHA-256 verificados al inicio (Bloque 0) y al cierre (Bloque 4):

- `results/final_runs_full.json`: `86d41c8b43f50c0260bd31eae0a7e2ac5a4c175824569b38b3ac8c3fcb715a98` (sin cambios; 389/389 runs oficiales).
- `src/paper_figures.py`: `351845ef21e03767c67f3049e25e1f05d96afa13204a9f06590e01d795646f6c` (sin cambios).
- `paper/figures/` y `paper/tables/`: no modificados.
- **No se relanzó `--mode full`. No se ejecutó `git push` ni commits locales.**

## 2. Matriz de verificación P1–P3

| ID | Prioridad | Estado | Evidencia / Artefacto |
|---|---|---|---|
| P1-01 | P1 | **PASS** | Manuscrito migrado por completo a `full` ($n=25$ bloques); cero `<PENDIENTE_FULL>`, cero cifras `standard` (`0.9625`, `0.9812`, `0.9977`). |
| P1-02 | P1 | **PASS** | `Random Forest` (300 árboles, `random_state=seed`) integrado en los 25 bloques (`results/final_rf_kfold_full.csv`, `0.9938 ± 0.0022` Macro F1). |
| P1-03 | P1 | **PASS** | `results/final_kfold_metrics_all16_full.csv` (400 filas = 16 modelos × 25 bloques), 0 faltantes en `κ` y `MCC`. Fidelidad verificada vs. `final_kfold_results_by_fold_full.csv`: `max |ΔF1| = 5.00e-5`, `max |ΔAcc| = 4.55e-5` (umbral `1e-3`). |
| P1-04 | P1 | **PASS** | Cuadro 2 (`tab:M1`) en `Articulo/src/tablas/tabla_M1_comparativa_maestra.tex`: 16 modelos × 9 columnas legibles LLNCS con Acc., Macro F1, `κ/MCC`, Reglas, Paráms., Inf. (ms), Mem. (MB) y Parsim. |
| P1-05 | P1 | **PASS** | §3 declara explícitamente TSK orden 0 (`14K + 22R`) vs. TSK orden 1 (`14K + 22·8·R_act`), inicialización `np.linspace` de MFs vs. K-Means por clase para reglas, y poda física (GA+FIS) vs. enmascaramiento (GA+ANFIS). |
| P1-06 | P1 | **PASS** | Eq. (2) (`eq:fitness`) coincide con `src/final_experiments.py` (`w1=0.75, w2=0.15, w3=0.10, λ_cov=5.0`, `TP_act/TP_tot`, `N_uncovered`, `P_inval`) y documenta la colinealidad entre `R_act/R_tot` y `TP_act/TP_tot`. |
| P1-07 | P1 | **PASS** | Doble ciego limpio: `Author` vacío en `pdfinfo`, `Autor Anónimo` en portada, sin instituto/UTM/correos/créditos identificables. `pdftotext` = 0 fugas. |
| P1-08 | P1 | **PASS** | Figuras Iris LLNCS (`4.8 in`) integradas en §4 (`iris_fig02_pareto_frontera.pdf`, `iris_fig05_ablacion_reglas.pdf`, `iris_fig08_permutation_importance.pdf`); `fig01` removida según el orden de recorte del plan para cumplir ≤12 páginas y citada como material suplementario junto con `fig07` y `rigor02`. |
| P1-09 | P1 | **PASS** | Resumen, §4, §5 y §6 actualizados con `full` + RF, liderazgo honesto de RF/DT, resultado negativo de GA+FIS, `C vs. B` Holm (`0.2996`), estabilidad Jaccard (`0.250/0.216/0.216`) y `rice↔jute` (`39.7%`). |
| P1-10 | P1 | **PASS** | Pruebas `full16` integradas: `Friedman_7` (`χ²=138.051`, `p=2.58e-27`), `Friedman_16` (`χ²=351.708`, `p=9.23e-66`), 11 Wilcoxon con corrección Holm–Bonferroni (`results/final_wilcoxon_holm_full16_full.csv`). Ningún `p=0`. |
| P2-11 | P2 | **PASS** | Hiperparámetros, semillas `{10..50}`, `split_seed=42`, presupuestos `full`, coste `67.1 h` CPU (~84% GA+ANFIS) y librerías documentados en §3 y §5. |
| P2-12 | P2 | **PASS** | Erratas corregidas (`ANFIS \and PyGAD`, `agrónomo`, unidades, `Avance 2` eliminado del PDF, `%` en Babel español, `$3\times10^{-7}$`). |
| P2-13 | P2 | **PASS** | `Articulo/referencias.bib` con 20 entradas verificadas, incluyendo Breiman, Demšar 2006, Friedman, Wilcoxon, Cohen κ, Gorodkin MCC, Setnes, Ishibuchi & Nojima, Kingma & Ba, scikit-learn y PyTorch. |
| P2-14 | P2 | **PASS** | PDF LLNCS: **11 páginas** (límite 12), **0 errores LaTeX**, **0 referencias/citas indefinidas**; solo 1 caja marginal de `0.77 pt` en §3 (ver §4 abajo). |
| P3-15 | P3 | **PASS** | `results/final_runs_full.json` intacto; sin `git push` ni commits automáticos. |
| P3-16 | P3 | **PASS** | `Articulo/articulo.md` regenerado vía `pandoc` y este documento `docs/17_verificacion_plan_8_5.md` creado. |

## 3. Serie de figuras Iris corregida

- **Script:** `src/iris_paper_figures.py` (`py_compile` OK).
- **Salidas:**
  - `paper/iris_figures/` (`7.1 in`, 13 figuras × PDF/SVG/PNG 300 dpi = 39 archivos).
  - `paper/iris_figures_llncs/` (`4.8 in`, 13 figuras × PDF/SVG/PNG 300 dpi = 39 archivos).
- **Correcciones clave aplicadas y verificadas visualmente:**
  - `fig01`: Random Forest integrado como modelo 16; `wilcoxon_p` con mathtext científico; cabecera `p Wilcoxon (crudo)`; recorte derecho eliminado; apilado `2×1` automático para `--width-in 4.8`.
  - `fig02`: leyenda `Pesos (w1 F1 val / w2 reglas / w3 params)` (eliminado `"F1 test"`); `W3 = 0.60/0.25/0.15`; reglas activas `(Xr)` junto a cada punto; `A W3` despejado de la caja inferior.
  - `fig03`: línea base corregida a `GA+ANFIS B (sin rep.)`; marcador naranja visible en `pomegranate*` con `0→1 regla`; `rice*`/`jute*` con `(0→1r)`.
  - `fig04` y `fig05`: metadatos `n=1` (`A: s=50/f=4`, `B: s=30/f=4`, `C: s=40/f=5`) e indexación unificada `t=(R mod K)+1 (R#)`.
  - `fig06`: centros iniciales corregidos a `linspace uniforme`; barras `± σ` escalonadas verticalmente por término; leyenda superior `ncol=2` sin recorte.
  - `fig08`: paleta y tramas validadas (`++`, `..`, `||`, `\\\`, `///`) **conservadas sin cambios**.
  - `rigor01`: reconciliado `χ²(5)=108.89 / 109.02 / 109.07` (según redondeo/empates) y `p` en mathtext.
  - `rigor02`: mini-leyendas separadas por panel (`ax1` en `lower left`, `ax2` en `upper left`) sin solapar valores de `media`.
  - `rigor03`: fórmulas `ECE`/`Brier` convertidas a mathtext y separadas verticalmente; placeholder explícito (no existe `results/final_calibration_samples_full.csv`).
  - `concept01`: bloque `Validación` separado de `Test aislado` (flecha de `fitness` sale solo de `Validación`), `16` modelos, `MFs: linspace uniforme`, texto sin desbordes.
  - `concept02`: `n=25` vs. `n=1` etiquetados en panel 3, colores neutros en paneles 2–3, etiquetas `60%/65%` legibles y `−0.085` despejado.

## 4. Comandos ejecutados

```bash
uv run python -m py_compile src/iris_paper_figures.py
uv run python src/iris_paper_figures.py --tag full
uv run python src/iris_paper_figures.py --tag full --width-in 4.8 --output-dir paper/iris_figures_llncs
cd Articulo && pdflatex -interaction=nonstopmode articulo.tex && bibtex articulo && pdflatex -interaction=nonstopmode articulo.tex && pdflatex -interaction=nonstopmode articulo.tex
pdfinfo Articulo/articulo.pdf
pdftotext Articulo/articulo.pdf /tmp/articulo_txt.txt
pandoc Articulo/articulo.tex -o Articulo/articulo.md
```


## Adenda de cierre editorial COMIA 2027 (auditoría final)

### 1. Reconciliación de `p_raw` (Fig. 1b) vs. `p_Holm` (§4.2)
- **Causa raíz exacta:** `results/final_kfold_results_by_fold_full.csv` almacena `test_macro_f1` redondeado a 4 decimales (diferencia máxima de `7.03×10⁻⁵` a `9.82×10⁻⁵` frente a `results/final_kfold_metrics_all16_full.csv`). Ese redondeo introducía empates artificiales (`ties=1` en FIS Puro A, `ties=3` en ANFIS sin GA B, `ties=1` en ANFIS sin GA C), provocando que `scipy.stats.wilcoxon(..., method='auto')` cambiara de prueba **exacta** a **aproximación normal** en `src/iris_paper_figures.py`.
- **Solución (fuente única de verdad):** `load_kfold()` en `src/iris_paper_figures.py` ahora lee `results/final_kfold_metrics_all16_full.csv` con precisión completa. Los 11 contrastes verificados contra `results/final_wilcoxon_holm_full16_full.csv` son:

| Rango | Mult. | Contraste | W | `p_raw` | `p_raw × mult` | `p_Holm` | Sig. Holm |
|---:|---:|---|---:|---:|---:|---:|:---:|
| 1 | 11 | FIS Puro (B) vs GA+FIS (B) | 0.0 | `5.9605e-08` | `6.5565e-07` | `6.5565e-07` | Sí |
| 2 | 10 | ANFIS sin GA (A) vs GA+ANFIS (A) | 0.0 | `5.9605e-08` | `5.9605e-07` | `6.5565e-07` | Sí |
| 3 | 9 | FIS Puro (C) vs GA+FIS (C) | 0.0 | `5.9605e-08` | `5.3644e-07` | `6.5565e-07` | Sí |
| 4 | 8 | Random Forest vs GA+ANFIS (C) | 0.0 | `5.9605e-08` | `4.7684e-07` | `6.5565e-07` | Sí |
| 5 | 7 | MLP Base vs GA+ANN | 2.0 | `1.7881e-07` | `1.2517e-06` | `1.2517e-06` | Sí |
| 6 | 6 | ANFIS sin GA (C) vs GA+ANFIS (C) | 22.0 | `3.1948e-05` | `1.9169e-04` | `1.9169e-04` | Sí |
| 7 | 5 | Random Forest vs Decision Tree | 1.5 | `3.2699e-05` | `1.6350e-04` | `1.9169e-04` | Sí |
| 8 | 4 | ANFIS sin GA (B) vs GA+ANFIS (B) | 32.0 | `1.6230e-04` | `6.4921e-04` | `6.4921e-04` | Sí |
| 9 | 3 | FIS Puro (A) vs GA+FIS (A) | 37.0 | `3.2908e-04` | `9.8723e-04` | `9.8723e-04` | Sí |
| 10 | 2 | Decision Tree vs GA+ANFIS (C) | 53.0 | `2.2553e-03` | `4.5105e-03` | `4.5105e-03` | Sí |
| 11 | 1 | GA+ANFIS (C) vs GA+ANFIS (B) | 123.0 | `2.9961e-01` | `2.9961e-01` | `2.9961e-01` | No |

### 2. Desglose exacto de horas de CPU (`results/final_runs_full.json`, `train_time_s`)
| Bloque | Runs | Segundos | Horas |
|---|---:|---:|---:|
| GA+ANFIS K-Fold (A/B/C) | 75 | 180 810.67 | 50.2252 |
| GA+ANFIS Pareto (A/B/C) | 12 | 22 889.08 | 6.3581 |
| *Subtotal GA+ANFIS* | *87* | *203 699.75* | *56.5833* |
| GA+ANN | 25 | 35 378.54 | 9.8274 |
| GA+FIS (A/B/C) | 75 | 2 176.12 | 0.6045 |
| ANFIS sin GA (A/B/C) | 75 | 263.85 | 0.0733 |
| MLP Base | 25 | 54.16 | 0.0150 |
| Decision Tree | 25 | 0.20 | 0.0001 |
| FIS Puro (A/B/C) | 75 | 0.00 | 0.0000 |
| Coverage / Rule Ablation | 2 | 0.00 | 0.0000 |
| **TOTAL JSON** | **389** | **241 572.60** | **67.1035** |
| Random Forest (suplemento) | 25 | 21.20 | 0.0059 |
| **TOTAL JSON + RF** | **414** | **241 593.80** | **67.1094** |

### 3. Reglas decodificadas y bibliografía
- `R#28` (`coffee`, ΔF1 = 0.1071) y `R#100` (`rice`, ΔF1 = 0.0047) incluidas en §5.2 en unidades físicas (`c ± σ`) desde `GA+ANFIS B, seed=30, fold=4` (1-indexado). Muestras `424` y `435`: índices 0-based en `X_te` (`n=440`) de ese mismo bloque.
- `cropdataset` en `Articulo/referencias.bib` actualizado a **Madhura Atmaram Bhagat** (Kaggle, 2024); acrónimos `{ANFIS}`, `{PyTorch}`, `{Python}`, `{K}` protegidos; `ishibuchi2009multiobjective`, `gad2024pygad` y `kingma2015adam` corregidos.
- `Articulo/articulo.pdf`: **12/12 páginas**, **0 errores**, **0 overfull**, **`warning$ -- 0`** en BibTeX, metadatos anónimos vacíos.
