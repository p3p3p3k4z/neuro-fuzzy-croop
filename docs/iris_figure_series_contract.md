# Contrato visual y registro de la serie Iris de figuras

Script: `src/iris_paper_figures.py`  
Salida por defecto: `paper/iris_figures/`  
Alcance: 13 figuras × 3 formatos (PDF, SVG y PNG 300 dpi) = 39 archivos.

Este documento fija el contrato de estilo, codificación, fuentes de datos y
correspondencia con las skills de Iris para la serie de figuras del artículo.
La serie es independiente de `src/paper_figures.py`, `paper/figures/` y
`paper/tables/`, que no se modifican.

## 1. Uso y criterios de reproducibilidad

```bash
uv run python src/iris_paper_figures.py --tag full
uv run python src/iris_paper_figures.py --tag full --output-dir /tmp/opencode/iris_preview
uv run python src/iris_paper_figures.py --help
```

- `--tag` por defecto es `full` y lee los artefactos `*_full.*` de `results/`.
- `--output-dir` por defecto es `paper/iris_figures/`.
- El script solo lee `results/`; no escribe en `results/`, `reporte/`,
  `paper/figures/` ni `paper/tables/` y no modifica `src/paper_figures.py`.
- Todos los PNG se guardan a 300 dpi con fondo blanco puro (`#FFFFFF`) y sin
  transparencia. Los PDF incrustan DejaVu Sans (TrueType/CID) y los SVG
  conservan texto editable (`svg.fonttype: none`).

## 2. Tamaño, tipografía y composición

- Ancho común: 7.1 in (180.3 mm), tamaño de doble columna para IEEE/Elsevier.
- Todas las figuras se diseñan a tamaño final real; no se reescalan en el
  manuscrito. Las alturas van de 3.0 a 6.35 in (tabla del registro).
- Tipografía: DejaVu Sans. Tamaños base: texto 7.5 pt, títulos 8.0 pt,
  etiquetas de ejes 8.0 pt, ticks 7.0 pt y leyendas 6.8 pt; las anotaciones
  secundarias bajan hasta 5.4 pt solo cuando el dato está además codificado
  por posición o etiqueta directa.
- Sin títulos redundantes en figuras de un solo panel (el título de la figura
  va en el caption). Los paneles múltiples llevan títulos cortos o letras
  `a`/`b`/`1`–`3` según el caso.
- Sin sombras, brillos, degradados ni fondos crema/oscuros. Fondo blanco puro
  `#FFFFFF`, ejes y texto en tinta oscura.
- Rejilla: `#D5C4A1` con `alpha=0.7`; separadores familiares `#E5E5E5`. La
  rejilla es auxiliar y nunca codifica una categoría.

## 3. Paleta Gruvbox bloqueada y contrastes

| Rol | Hex | Contraste vs blanco | Uso |
|---|---|---:|---|
| Texto principal | `#282828` | 14.74:1 | Etiquetas de panel, títulos de eje, texto de celdas oscuras |
| Texto secundario / ejes | `#3C3836` | 11.60:1 | Ticks, etiquetas, anotaciones, bordes de ejes |
| Neutro oscuro | `#665C54` | 6.51:1 | MLP Base, texto auxiliar |
| Neutro medio | `#7C6F64` | 4.87:1 | Categoría marginal, marcadores iniciales, curvas auxiliares |
| RF auxiliar | `#504945` | 8.82:1 | Random Forest (solo fig08) |
| Sistema A | `#458588` | 4.23:1 | A = K=3; marcas, líneas y tramas |
| Sistema B | `#B16286` | 4.23:1 | B = K=5; marcas, líneas y tramas |
| Sistema C | `#CC241D` | 5.47:1 | C = K=7; marcas, líneas y tramas |
| GA+ANN | `#D65D0E` | 3.87:1 | Familia GA+ANN; no se usa como color de texto |
| Rejilla | `#D5C4A1` | 1.72:1 | Rejilla decorativa de ejes |
| Rejilla clara | `#E5E5E5` | 1.26:1 | Separadores entre familias |

Reglas de contraste:

- Todo el texto usa `#3C3836` o `#282828`; nunca se escribe texto en colores
  de sistema. El único texto de color es `PLACEHOLDER` en `#CC241D`
  (5.47:1, negrita 10.5 pt) de `iris_rigor03_calibracion_hook`.
- Los colores de sistema y `#D65D0E` superan 3:1 (umbral WCAG para elementos
  gráficos no textuales) pero A, B y GA+ANN no superan 4.5:1; por eso jamás
  se usan para texto y siempre van con codificación redundante.
- A, B y el neutro `#7C6F64` tienen luminancia casi idéntica en escala de
  grises (114–126 en luma sRGB). La identidad nunca depende solo del color:
  cada color se acompaña de forma, relleno, estilo de línea, trama o etiqueta
  directa (sección 4 y `docs/iris_figure_review.md`).
- El color secuencial de la matriz de confusión (`#EFE4EB → #D6B5C6 →
  #B16286 → #7A3F5C → #282828`, celdas vacías en blanco) es monótono en
  luminancia; el texto de cada celda elige blanco o `#3C3836` según el
  contraste local.

## 4. Codificación fija de sistemas, familias y pesos

### Sistemas (`A`/`B`/`C`, equivalentes a K=3/5/7)

| Sistema | Color | Trama | Estilo de línea |
|---|---|---|---|
| A (K=3, 66 reglas) | `#458588` | `///` | sólida `-` |
| B (K=5, 110 reglas) | `#B16286` | `\\\` | discontinua `--` |
| C (K=7, 154 reglas) | `#CC241D` | `xx` | punteada `:` |

La identidad del sistema se refuerza con etiqueta directa en el eje (`Sistema A`,
`GA+ANFIS B`, paneles separados) y, donde hay curvas, con marcador o estilo de
línea además del color (fig02, fig06, rigor02).

### Familias de modelo

| Familia | Marcador | Relleno | Color base | Trama | Línea |
|---|---|---|---|---|---|
| Decision Tree | `v` | lleno | `#3C3836` | `oo` | `:` |
| MLP Base | `o` | lleno | `#665C54` | `--` | `--` |
| GA+ANN | `P` | lleno | `#D65D0E` | `..` | `-.` |
| FIS Puro | `o` | abierto | color del sistema | `||` | `:` |
| ANFIS sin GA | `s` | abierto | color del sistema | `\\\` | `--` |
| GA+FIS | `^` | lleno | color del sistema | `xx` | `-.` |
| GA+ANFIS | `D` | lleno | color del sistema | `///` | `-` |
| Random Forest (auxiliar) | `X` | lleno | `#504945` | `++` | `-` |

- En modelos con sistema, el color de sistema reemplaza al color base; la
  forma y el relleno siguen identificando a la familia.
- Las tramas de familia son únicas entre las ocho entradas para que las
  barras de `fig08` sigan siendo distinguibles en gris y en daltonismo.
- Categorías de impacto de `fig05`: Crítica `#CC241D` + `///`; Moderada
  `#D65D0E` + `...`; Marginal/Redundante `#7C6F64` + `xx`.

### Pesos multiobjetivo (`W1`–`W4`)

Orden real del código (`src/final_experiments.py`): `w1` (F1 validación) / `w2` (poda de reglas `R_act/R_tot`) / `w3` (poda de parámetros `TP_act/TP_tot`).

| Código | `w1` / `w2` / `w3` |
|---|---|
| W1 | 0.90 / 0.05 / 0.05 |
| W2 | 0.75 / 0.15 / 0.10 |
| W3 | 0.60 / 0.25 / 0.15 |
| W4 | 0.50 / 0.35 / 0.15 |

### Orden y etiquetas canónicas

- Orden de variantes (`MODEL_ORDER`, 15 variantes): Decision Tree, MLP Base,
  GA+ANN, FIS Puro A/B/C, GA+FIS A/B/C, ANFIS sin GA A/B/C, GA+ANFIS A/B/C.
- Sistemas siempre A, B, C. Cultivos en orden alfabético del CSV (22 cultivos:
  apple, banana, blackgram, chickpea, coconut, coffee, cotton, grapes, jute,
  kidneybeans, lentil, maize, mango, mothbeans, mungbean, muskmelon, orange,
  papaya, pigeonpeas, pomegranate, rice, watermelon).
- Variables con unidades: `N (kg/ha)`, `P (kg/ha)`, `K (kg/ha)`,
  `Temperatura (°C)`, `Humedad (%)`, `pH`, `Lluvia (mm)`. En `fig06`
  `pH` no lleva unidad; en `fig08` el eje es importancia por permutación en
  Δ Macro F1 con media ± DE.
- Etiquetas métricas: `Macro F1 test`, `Macro F1 validación`, `Δ Macro F1
  test por bloque (GA − base)`; los puntos individuales representan bloques
  `seed × fold` (25 bloques = 5 semillas × 5 folds).

## 5. Registro de figuras

Todas las figuras miden 7.1 in de ancho. Alturas y fuentes:

| # | Archivo (sin extensión) | Altura | Tipo | Fuente de datos principal | Codificación / lectura |
|---|---|---:|---|---|---|
| 1 | `iris_fig01_kfold_macro_f1` | 5.7 in | Principal | `results/final_kfold_results_by_fold_full.csv`; Wilcoxon pareado con `scipy.stats.wilcoxon` | 375 bloques individuales + media ± DE por variante (panel a) y deltas pareados GA − base con p de Wilcoxon (panel b); 15 variantes |
| 2 | `iris_fig02_pareto_frontera` | 3.65 in | Principal | `results/final_pareto_front_full.csv` | 12 puntos (3 sistemas × 4 pesos, seed=10, fold=1), frontera Pareto con borde negro y mayor tamaño, línea `y = x`, tabla de pesos |
| 3 | `iris_fig03_cobertura` | 5.5 in | Principal | `results/final_runs_full.json` (run `Coverage Ablation`) + `results/final_class_coverage_report_full.csv` | 22 pares antes (`GA+ANFIS B` sin reparación) / después (Avance 2, `seed=42`, partición fija); círculo abierto vs cuadrado; 3 cultivos recuperados marcados con `*`, fila en negrita y conteo `0→1r` |
| 4 | `iris_fig04_poda_reglas` | 5.9 in | Principal | `results/final_runs_full.json` (`Rule Ablation` → `pruning_grids`) + `final_class_coverage_report_full.csv` | 22 cultivos × K términos por sistema; celdas activas con trama/color del sistema; 25/66, 40/110 y 55/154 activas |
| 5 | `iris_fig05_ablacion_reglas` | 6.1 in | Principal | `results/final_rule_ablation_report_full.csv` | Top 3/2/2 por categoría (Crítica/Moderada/Marginal) y sistema; Δ F1 validación leave-one-rule-out; 7 barras por panel |
| 6 | `iris_fig06_reconfiguracion_mfs` | 4.45 in | Principal | `results/final_runs_full.json` (`Rule Ablation` → `mfs_comparison`); universos de `src/data_loader.py` | Centros iniciales `linspace` uniforme (círculo abierto) vs centros optimizados ± σ separados verticalmente por término (rombo) en universo normalizado [0,1] para 7 variables × K (`n=1`: A s=50/f=4, B s=30/f=4, C s=40/f=5) |
| 7 | `iris_fig07_matriz_confusion` | 6.35 in | Principal | `results/final_auditoria_aciertos_fallas_por_cultivo_full.csv` + `results/final_pares_confundidos_test_full.csv` | Matriz 22×22 de GA+ANFIS B sobre 25 bloques (11 000 muestras; 500/cultivo); color log, conteos en diagonal y celdas ≥10; exactitud global 97.6 % (10 738/11 000) |
| 8 | `iris_fig08_permutation_importance` | 4.55 in | Principal | `results/final_comparativa_permutation_importance_full.csv` | 5 modelos × 7 variables; barras horizontales agrupadas, trama única por modelo, media ± DE (25 bloques), orden por importancia media |
| R1 | `iris_rigor01_friedman_nemenyi` | 3.0 in | Rigor | `results/final_kfold_results_by_fold_full.csv` (6 modelos, 25 bloques); contraste con `results/final_statistical_tests_full.csv` | Rangos medios de Friedman + CD de Nemenyi (α=0.05, CD=1.51); χ²(5)=108.89, p<0.001; corchetes `n.s.` para cliques no significativos |
| R2 | `iris_rigor02_estabilidad_poda` | 3.65 in | Rigor | `results/final_runs_full.json` (`best_mask` enlazado por `run_key` a los 25 bloques K-Fold) | Panel a: Jaccard medio por bloque (25 puntos + media ± DE) para GA+ANFIS y GA+FIS A/B/C. Panel b: ECDF de la frecuencia de activación de reglas por bloque; marcador por sistema y línea sólida/discontinua por familia |
| R3 | `iris_rigor03_calibracion_hook` | 3.35 in | Rigor | Hook `results/final_calibration_samples_full.csv` | Placeholder explícito si el CSV no existe (estado actual). Si existe, calcula ECE y Brier por modelo con 5 bins de confianza [0,1] y dibuja curva de fiabilidad |
| C1 | `iris_concept01_architecture` | 3.65 in | Conceptual | Metadatos reales de los artefactos (`final_runs_full.json`, `final_kfold_results_by_fold_full.csv`, `final_pareto_front_full.csv`) | Diagrama de flujo datos → base difusa → optimización → evaluación y realimentación de fitness; cifras reales de la campaña: 389/389 corridas = 375 bloques + 12 Pareto + 2 ablaciones |
| C2 | `iris_concept02_graphical_abstract` | 4.45 in | Conceptual | `final_kfold_results_by_fold_full.csv`, `final_runs_full.json`, `final_pareto_front_full.csv` | Tres paneles honestos: rendimiento K-Fold de 8 variantes, poda de GA+ANFIS (60–65 % reglas y parámetros), límites de GA+FIS y reparación de cobertura; footer con cifras verificadas |

### Verificación de cifras clave

- `fig01`: 375 filas = 15 variantes × 25 bloques. Medias de test (3 decimales):
  DT 0.983, MLP 0.947, GA+ANN 0.976, FIS Puro A/B/C 0.662/0.929/0.950,
  GA+FIS A/B/C 0.631/0.855/0.865, ANFIS sin GA A/B/C 0.908/0.967/0.966,
  GA+ANFIS A/B/C 0.974/0.976/0.978.
- `fig03`: Macro F1 de 22 cultivos 0.9545 → 0.9793 (+0.0248); cultivos sin
  reglas activas 3 → 0; antes con 0 reglas activas: jute, pomegranate y rice
  (jute 0.722→0.976; rice 0.756→0.974; pomegranate mantiene F1 1.0 y pasa de
  0 a 1 regla activa). No se dibuja ningún punto que no exista en el vector
  original.
- `fig04`: máscaras de `pruning_grids` A/B/C con K=3/5/7: 25/66 (38 %),
  40/110 (36 %), 55/154 (36 %) reglas activas.
- `fig05`: 120 filas evaluadas en total (25+40+55); la figura muestra 7 barras
  por sistema (3/2/2 por categoría), orden ascendente para que el mayor Δ F1
  quede arriba.
- `fig06`: `mfs_comparison` de A/B/C; 7 variables × K centros; no se
  modifican los universos físicos de `src/data_loader.py`.
- `fig07`: reconstrucción reconciliada: suma de la matriz 11 000 = TP
  10 738 + FN 262; 500 muestras por cultivo en 25 bloques; cada error de
  pares coincide con `final_pares_confundidos_test_full.csv`.
- `fig08`: 5 modelos × 7 variables = 35 filas; media ± DE por variable.
- `rigor01`: rangos medios exactos 1.76, 1.86, 2.46, 4.04, 4.88, 6.00 para
  GA+ANFIS B, GA+ANN, ANFIS sin GA B, MLP Base, FIS Puro B y GA+FIS B;
  CD Nemenyi = 1.51.
- `rigor02`: Jaccard medio de GA+ANFIS A/B/C = 0.250/0.216/0.216 y de
  GA+FIS A/B/C = 0.353/0.324/0.288; 25 bloques por modelo.
- `concept02`: GA+ANFIS 0.974–0.978 frente a DT 0.983; reducción de reglas
  60.0/64.8/64.6 % y de parámetros 59.8/64.5/64.4 % (≈60–65 %);
  deltas GA+FIS − FIS Puro A/B/C = −0.031/−0.074/−0.085; cobertura
  0.9545→0.9793 con 3 cultivos recuperados.

## 6. Hook de calibración (rigor03)

Contrato del archivo esperado:

- Ruta: `results/final_calibration_samples_full.csv` para `--tag full`
  (para otros tags se aplica el sufijo `_suffix(tag)`).
- Columnas obligatorias: `model`, `confidence`, `correct` (0/1). Se eliminan
  filas con nulos y se recortan `confidence` y `correct` a [0,1].
- Cálculo previsto: 5 bins de igual amplitud en [0,1]; por modelo y bin se
  calcula confianza media y exactitud observada; ECE = Σ_b (n_b/N) ·
  |acc_b − conf_b|; Brier = (1/N) Σ_i (p_i − y_i)².
- Estado actual: el archivo no existe. La auditoría de inferencia
  (`final_casos_inferencia_auditados_full.json`) solo contiene 2 casos con
  confianza, insuficiente para ECE/Brier. La figura muestra un placeholder
  explícito con fondo blanco y no grafica puntos inventados. Al conectar el
  CSV, el mismo script dibuja curvas, ECE y Brier reales sin cambiar el
  contrato de estilos.

## 7. Skills de Iris usadas y su figura

| Skill | Rol en esta serie | Dónde se aplica |
|---|---|---|
| `iris` | Semántica de color, jerarquía tipográfica, etiquetas y unidades, fondo blanco puro y paleta Gruvbox bloqueada | Todas (fig01–fig08, rigor01–rigor03, concept01–concept02) |
| `figure-series` | Contrato compartido de color + marcador + línea/trama + orden fijo de 15 variantes + registro de fuentes | Todas; especialmente fig01/fig02/fig04/fig06/fig08 y rigor02 |
| `compose-figure` | Composición multipanel y asignación de espacio a tamaño final 7.1 in, gridspec y leyendas fuera de ejes | fig01, fig04, fig05, fig06, rigor02, rigor03, concept01, concept02; tamaño único en todas |
| `show-individuals` | Mostrar observaciones individuales junto a resúmenes cuando aporta trazabilidad | fig01 (375 puntos + media±DE), fig02 (12 puntos), fig03 (22 pares por cultivo), fig04 (celdas de reglas), fig06 (K centros), fig07 (conteos), fig08 (media±DE), rigor02 (25 puntos de bloque + ECDF) |
| `graphical-abstract` | Resumen visual honesto con hallazgo central y cifras verificadas | `concept02` (y `concept01` para el flujo metodológico) |
| `review-figure` | Revisión crítica de figuras y corrección de solapamientos, ambigüedad y ruido | Todas; correcciones registradas en `docs/iris_figure_review.md` (fig01, fig02, fig03, fig08, rigor01, rigor02, concept02) |
| `colorblind-friendly` | Validación en gris y simulación protan/deutan/tritan, redundancia de canales y contraste | Todas; cambios clave en fig08 (tramas únicas), rigor02 (marcadores por sistema), fig02 (línea + marcador + etiqueta), fig03 (forma + relleno + `*`), fig04/fig05 (tramas por sistema/categoría) |
| `journal-ready` | PDF/SVG vectorial con fuentes incrustadas, PNG 300 dpi, ancho de doble columna y sin artefactos decorativos | Todas las 13 figuras y los 39 archivos |
| `verify-evidence` | Reconciliación de cifras contra los artefactos fuente (matriz 22×22, vectores de cobertura, conteos de reglas, ranks y deltas) | fig01, fig03, fig04, fig05, fig07, rigor01, rigor02, concept02 |

No se usan en esta serie las skills de Iris específicas de otros dominios
(filogenética, bioinformática, Office, Solana, etc.), por no ser aplicables
al artículo. La auditoría de legibilidad y daltonismo está en
`docs/iris_figure_review.md`.

## 8. Reglas para cambios futuros

1. No editar manualmente los archivos de `paper/iris_figures/`; regenerar con
   `uv run python src/iris_paper_figures.py --tag full`.
2. Cualquier figura nueva o cambio de codificación debe actualizar este
   contrato y `docs/iris_figure_review.md`.
3. Mantener la paleta Gruvbox, el ancho de 7.1 in, el fondo blanco y la
   redundancia color + forma/trama/línea/etiqueta.
4. No modificar `src/paper_figures.py`, `paper/figures/`, `paper/tables/`,
   `results/` ni `reporte/` desde este script.
5. Antes de publicar, revisar los PNG al 100 % de tamaño y repetir la prueba
   de grises y simulación de daltonismo.
