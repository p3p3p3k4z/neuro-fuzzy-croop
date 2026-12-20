# Plan de corrección del reporte — D1–D28

Fecha: 2026-12-20
Alcance: correcciones verificadas contra los artefactos `standard` (`results/final_*` sin sufijo) y lo que queda marcado como `<PENDIENTE_FULL>` hasta completar la corrida `--mode full --tag full`.

Leyenda:
- **Inmediata**: se puede aplicar ya; el texto corregido es válido con los artefactos actuales (`standard`, 1 semilla, 5 folds).
- **Inmediata + `<PENDIENTE_FULL>`**: aplicar ya la corrección de redacción/alcance; cuando termine `full`, sustituir los valores marcados.
- **`<PENDIENTE_FULL>`**: no inventar valores; completar solo tras `uv run python src/paper_figures.py --tag full` y la actualización de resúmenes.

Ficheros del reporte:
- `reporte/src/Reporte Tecnico Final.tex` (Abstract, línea 75)
- `reporte/src/secciones/seccion1_introduccion.tex`
- `reporte/src/secciones/seccion2_metodologia.tex`
- `reporte/src/secciones/seccion3_resultados.tex`
- `reporte/src/secciones/seccion4_discusion.tex`
- `README.md`

---

## 1. Correcciones inmediatas (texto exacto)

### D1 — Abstract: no afirmar que Wilcoxon valida significancia
**Archivo/línea:** `reporte/src/Reporte Tecnico Final.tex:75`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

Actual:
```latex
...así como pruebas estadísticas no paramétricas (Wilcoxon y Friedman) que validan la significancia de las diferencias observadas entre modelos.
```

Reemplazo:
```latex
...así como pruebas estadísticas no paramétricas: Friedman detecta diferencias globales entre modelos ($p=3.83\times10^{-4}$, 5 bloques fold$\times$semilla), mientras que los contrastes Wilcoxon pareados no alcanzan el nivel 0.05 con 5 bloques ($p\ge0.0625$).
```

`<PENDIENTE_FULL>`: actualizar $p$ de Friedman y Wilcoxon y los bloques ($n=25$) cuando termine `full`.

### D2 — Abstract/introducción/metodología: separar semilla de partición y semilla experimental
**Archivo/línea:** `reporte/src/Reporte Tecnico Final.tex:75`; `seccion1_introduccion.tex:11`; `seccion2_metodologia.tex:168`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

Abstract, actual:
```latex
...utilizando validación cruzada K-Fold estratificada con 5 divisiones y semilla fija 42.
```

Reemplazo:
```latex
...utilizando validación cruzada K-Fold estratificada con 5 divisiones (semilla de partición 42; semilla experimental 10 en modo standard y cinco semillas $\{10,20,30,40,50\}$ en modo full).
```

`seccion1_introduccion.tex:11`, actual:
```latex
El sistema se evalúa sobre un dataset de 2,200 parcelas reales, particionado estratificadamente en entrenamiento, validación y prueba con semilla fija 42, garantizando que los datos de prueba nunca se utilicen durante el entrenamiento ni la selección de modelos.
```

Reemplazo:
```latex
El sistema se evalúa sobre un dataset de 2,200 parcelas reales, particionado estratificadamente en entrenamiento, validación y prueba con semilla de partición fija 42, garantizando que los datos de prueba nunca se utilicen durante el entrenamiento ni la selección de modelos. La semilla experimental de los modelos es 10 en el modo \texttt{standard} y $\{10,20,30,40,50\}$ en el modo \texttt{full}.
```

`seccion2_metodologia.tex:168`, actual:
```latex
Los resultados presentados se ejecutaron en el modo de cuaderno (standard) con 1 semilla, población de 15 individuos y 15 generaciones para pruebas rápidas. El modo oficial (--mode full) ejecuta 5 semillas independientes ($\{10, 20, 30, 40, 50\}$) con población de 30 individuos y 50 generaciones, documentado como trabajo futuro en la entrega final.
```

Reemplazo:
```latex
Los resultados presentados se ejecutaron en el modo de cuaderno (\texttt{standard}) con 1 semilla experimental (semilla de partición 42), población de 15 individuos y 15 generaciones. El modo oficial (\texttt{--mode full}) está implementado con 5 semillas experimentales independientes ($\{10, 20, 30, 40, 50\}$) y población de 30 individuos y 50 generaciones sobre la misma semilla de partición 42; sus resultados se reportan cuando la corrida completa termina.
```

### D3 — Presupuesto temporal de `--mode full`
**Archivo/línea:** `seccion3_resultados.tex:9`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

Actual:
```latex
...su ejecución completa tomaría entre 8 y 12 horas en CPU.
```

Reemplazo:
```latex
...el presupuesto estimado es de al menos 16.6 horas solo para los runs principales (aproximadamente 17.9 horas incluyendo el barrido de Pareto), sin contar el overhead de auditoría y validación.
```

`<PENDIENTE_FULL>`: añadir el tiempo total real medido al completar la corrida.

### D4 — Narrativa `standard` vs `full` y estado del CLI
**Archivo/línea:** `seccion3_resultados.tex:9`; `seccion2_metodologia.tex:168`; `README.md:84`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

`seccion3_resultados.tex:9`, reemplazo completo de la nota:
```latex
\noindent\textbf{Nota sobre el modo de resultados:} Salvo indicación explícita, los valores reportados corresponden al modo \texttt{standard} (1 semilla experimental, semilla de partición 42, 30 épocas finales, 5 folds estratificados). El modo oficial \texttt{--mode full} (5 semillas $\{10,20,30,40,50\}$, población 30, 50 generaciones) se ejecuta mediante la CLI restaurada \texttt{run\_final\_experiments.py}; la corrida completa está \texttt{<PENDIENTE\_FULL>} al cierre de esta versión y su presupuesto estimado es $\ge 16.6$ h para los runs principales ($\sim 17.9$ h con Pareto), sin overhead de auditoría.
```

`<PENDIENTE_FULL>`: cambiar `está \texttt{<PENDIENTE\_FULL>}` por "se encuentra en ejecución" o "fue completada en X h" según el estado real.

### D5 — Reducción estructural de GA+ANFIS B
**Archivo/línea:** `seccion3_resultados.tex:52`  
**Tipo:** Inmediata

Actual:
```latex
...lo que representa una reducción estructural superior al 60 \% sin perder más de 2 puntos de Macro F1 respecto a ANFIS sin GA en el mismo sistema.
```

Reemplazo:
```latex
...lo que representa una reducción estructural del 59.82 \% (casi 60 \%) sin perder más de 2 puntos de Macro F1 respecto a ANFIS sin GA en el mismo sistema (0.9638 $\rightarrow$ 0.9625; $-0.13$ pp).
```

### D6 — Sistema B vs C en FIS Puro y ANFIS sin GA
**Archivo/línea:** `seccion3_resultados.tex:174` (párrafo mal ubicado en FIS Puro) y `:189`  
**Tipo:** Inmediata

Línea 174, actual:
```latex
El Sistema B resultó superior al Sistema A (0.9170 $\pm$ 0.0132 con 66 reglas) y al Sistema C (0.9700 con 154 reglas) en el contexto del ANFIS sin GA, confirmando que una granularidad intermedia evita tanto la subrepresentación como el sobreajuste.
```

Reemplazo (mantener en la sección de FIS Puro):
```latex
En la entrega final (K-Fold), el FIS Puro mostró un Macro F1 creciente con la granularidad: Sistema A $0.6635 \pm 0.0116$ (66 reglas), Sistema B $0.9331 \pm 0.0050$ (110 reglas) y Sistema C $0.9442 \pm 0.0061$ (154 reglas); el Sistema C obtiene el mayor F1 del FIS Puro a costa de más reglas y parámetros (3,486).
```

### D7 — Mejor F1 medio del ANFIS sin GA (corregir 0.9700 y la contradicción)
**Archivo/línea:** `seccion3_resultados.tex:184` y `:189`  
**Tipo:** Inmediata

Línea 184, actual:
```latex
\item ANFIS sin GA (Sistema C): 0.9700 de Macro F1 en Test, con 154 reglas y 27,202 parámetros.
```

Reemplazo:
```latex
\item ANFIS sin GA (Sistema C): 0.9703 $\pm$ 0.0035 de Macro F1 en Test, con 154 reglas y 27,202 parámetros.
```

Línea 189, actual:
```latex
El Sistema B presentó el mejor desempeño entre los tres en la entrega final, confirmando que 110 reglas representan un punto óptimo de granularidad para este dataset. El Sistema C, a pesar de tener más reglas (154) y más parámetros, presentó un Macro F1 de 0.9700, ligeramente superior al Sistema B (0.9638), lo que indica que una mayor granularidad puede mejorar la precisión pero con mayor complejidad estructural.
```

Reemplazo:
```latex
En la entrega final (K-Fold), el ANFIS sin GA presentó un Macro F1 medio creciente con la granularidad: Sistema A $0.9170 \pm 0.0132$ (66 reglas), Sistema B $0.9638 \pm 0.0106$ (110 reglas) y Sistema C $0.9703 \pm 0.0035$ (154 reglas). Por tanto, el Sistema C logra el mejor F1 medio del ANFIS sin GA con más reglas y parámetros (27,202 frente a 19,430); el Sistema B representa un compromiso intermedio de granularidad y coste, no el máximo de F1.
```

### D8 — Celdas `$-$` reemplazables en la tabla comparativa final
**Archivo/línea:** `seccion3_resultados.tex:33` (GA+ANFIS A, Accuracy) y `:38` (ANFIS sin GA C, Accuracy)  
**Tipo:** Inmediata

Línea 33, actual:
```latex
GA+ANFIS (Sistema A) & Neuro-difuso optimizado & 0.9655 $\pm$ 0.0080 & $-$ & 28.8 $\pm$ 2.3 & 5,111 $\pm$ 407 \\
```

Reemplazo:
```latex
GA+ANFIS (Sistema A) & Neuro-difuso optimizado & 0.9655 $\pm$ 0.0080 & 0.9659 $\pm$ 0.0078 & 28.8 $\pm$ 2.3 & 5,111 $\pm$ 407 \\
```

Línea 38, actual:
```latex
ANFIS sin GA (Sistema C) & Neuro-difuso base & 0.9703 $\pm$ 0.0035 & $-$ & 154 & 27,202 \\
```

Reemplazo:
```latex
ANFIS sin GA (Sistema C) & Neuro-difuso base & 0.9703 $\pm$ 0.0035 & 0.9705 $\pm$ 0.0032 & 154 & 27,202 \\
```

### D9 — Caption de ablación de reglas
**Archivo/línea:** `seccion3_resultados.tex:248`  
**Tipo:** Inmediata

Actual:
```latex
\caption{Importancia de reglas mediante prueba de ablación (leave-one-rule-out). Reglas \enquote{críticas} caen $\Delta$F1 $\approx 0.063$ (p. ej. R\#015 Garbanzo); el resto $\Delta$F1 $= 0.0000$ (redundantes).}
```

Reemplazo:
```latex
\caption{Importancia de reglas mediante ablación \emph{leave-one-rule-out} (referencia seed=10; 1 fold por sistema: A fold=1, B/C fold=4). Las reglas críticas alcanzan $\Delta$F1 entre 0.063 y 0.101 (máx. A 0.1013 R\#060 arroz; B 0.0635 R\#015 garbanzo; C 0.0632 R\#074 lenteja). Las reglas marginales/redundantes tienen $\Delta$F1 pequeño ($\approx 0$, no exactamente 0: hay deltas positivos y negativos; A 8/16, B 3/15 y C 5/38 no nulos).}
```

### D10 — Pareto: Validation, no Test; alcance de la dominancia
**Archivo/línea:** `seccion3_resultados.tex:255`, `:260`, `:264`; `seccion4_discusion.tex:11`  
**Tipo:** Inmediata

Línea 255, actual:
```latex
El frente de Pareto representa el equilibrio entre precisión (Macro F1 en Test) y complejidad estructural (número de reglas activas). Se generó para los sistemas A, B y C utilizando cuatro combinaciones de pesos de la función de aptitud.
```

Reemplazo:
```latex
El frente de Pareto representa el equilibrio entre precisión (Macro F1 de Validation) y complejidad estructural (número de reglas activas). Se generó para los sistemas A, B y C con cuatro combinaciones de pesos de la función de aptitud (seed=10, fold=1; 12 puntos en total); la frontera se define únicamente entre esos 12 puntos evaluados.
```

Línea 260, actual:
```latex
\caption{Frente de Pareto por sistema A, B y C con 4 combinaciones de pesos. Los puntos en la frontera superior izquierda son soluciones no dominadas: no existe otro modelo que mejore simultáneamente precisión y número de reglas.}
```

Reemplazo:
```latex
\caption{Frente de Pareto por sistema A, B y C con 4 combinaciones de pesos (seed=10, fold=1; 12 puntos). Eje Y = Macro F1 de Validation. Los puntos en la frontera superior izquierda no están dominados dentro de este conjunto evaluado, lo que no implica dominancia frente a otros modelos, folds o semillas.}
```

Línea 264, actual:
```latex
El punto correspondiente a GA+ANFIS (Sistema B) con pesos 0.75/0.15/0.10 se encuentra en la frontera no dominada, confirmando que es una solución óptima en el sentido de Pareto: no existe otro modelo que mejore simultáneamente la precisión y reduzca el número de reglas.
```

Reemplazo:
```latex
El punto de GA+ANFIS (Sistema B) con pesos 0.75/0.15/0.10 (46 reglas activas; Macro F1 Validation 0.9585; Macro F1 Test 0.9467) se encuentra en la frontera no dominada dentro de los 12 puntos evaluados: ninguno de los otros puntos mejora simultáneamente su Macro F1 de Validation y su número de reglas. Esta dominancia no se extiende fuera del conjunto evaluado.
```

`seccion4_discusion.tex:11`, actual:
```latex
Como se muestra en la Figura \ref{fig:pareto-front} (Frente de Pareto), el Sistema B con pesos 0.75/0.15/0.10 se encuentra en la frontera no dominada, confirmando que es una solución óptima: no existe otro modelo que mejore simultáneamente la precisión y reduzca el número de reglas. Este equilibrio es clave para la aplicabilidad práctica del sistema en entornos agrícolas reales, donde la explicabilidad es tan importante como la precisión.
```

Reemplazo:
```latex
Como se muestra en la Figura \ref{fig:pareto-front} (Frente de Pareto), el Sistema B con pesos 0.75/0.15/0.10 (46 reglas activas; Macro F1 Validation 0.9585; Macro F1 Test 0.9467) se encuentra en la frontera no dominada entre los 12 puntos evaluados (seed=10, fold=1): dentro de ese conjunto, ningún otro punto mejora simultáneamente el Macro F1 de Validation y el número de reglas. Este equilibrio es clave para la aplicabilidad práctica del sistema en entornos agrícolas reales, donde la explicabilidad es tan importante como la precisión.
```

### D11 — GA+FIS: quitar “significativamente”
**Archivo/línea:** `seccion3_resultados.tex:213`  
**Tipo:** Inmediata

Actual:
```latex
Aunque logró una reducción estructural importante, su desempeño predictivo es significativamente inferior al de los sistemas neuro-difusos, lo que confirma que la combinación de reglas difusas con entrenamiento neuronal (ANFIS) es necesaria para alcanzar altos niveles de precisión.
```

Reemplazo:
```latex
Aunque logró una reducción estructural importante, su desempeño predictivo es inferior en media al de los sistemas neuro-difusos (Macro F1 0.8368 frente a 0.9170--0.9703 en ANFIS sin GA y GA+ANFIS); no hay un contraste formal específico para GA+FIS en \texttt{final\_statistical\_tests.csv}. Esto sugiere que la combinación de reglas difusas con entrenamiento neuronal (ANFIS) es necesaria para alcanzar altos niveles de precisión.
```

### D12 — Reconfiguración de MFs: A mejora, B/C pierden
**Archivo/línea:** `seccion3_resultados.tex:325`  
**Tipo:** Inmediata

Actual:
```latex
La optimización genética reconfigura las funciones de membresía de forma asimétrica: los centros se desplazan y los anchos cambian de manera diferente en cada sistema. El Sistema A pasa de 66 a 28.8 reglas, el Sistema B de 110 a 44.2 y el Sistema C de 154 a 71.4, manteniendo o mejorando la precisión con menos reglas.
```

Reemplazo:
```latex
La optimización genética reconfigura las funciones de membresía de forma asimétrica: los centros se desplazan y los anchos cambian de manera diferente en cada sistema. El Sistema A pasa de 66 a 28.8 reglas y mejora la precisión (Macro F1 $0.9170 \rightarrow 0.9655$; Accuracy $0.9186 \rightarrow 0.9659$). El Sistema B pasa de 110 a 44.2 reglas con pérdida mínima (Macro F1 $0.9638 \rightarrow 0.9625$; Accuracy $0.9641 \rightarrow 0.9627$). El Sistema C pasa de 154 a 71.4 reglas con una caída apreciable (Macro F1 $0.9703 \rightarrow 0.9506$; Accuracy $0.9705 \rightarrow 0.9509$).
```

### D13 — Recall de pomegranate
**Archivo/línea:** `seccion3_resultados.tex:386`  
**Tipo:** Inmediata

Actual:
```latex
El recall por cultivo compara el desempeño de FIS Puro, ANFIS y GA+ANFIS en cada uno de los 22 cultivos, mostrando que algunos cultivos como pomegranate alcanzan un rendimiento perfecto en las tres familias.
```

Reemplazo:
```latex
El recall por cultivo compara el desempeño de FIS Puro, ANFIS y GA+ANFIS en cada uno de los 22 cultivos; en la auditoría de 1 fold (modelos B), ANFIS sin GA B y GA+ANFIS B alcanzan recall 1.0 en pomegranate, mientras que FIS Puro B obtiene 0.95.
```

### D14 — Figura de convergencia “multiseed” con 1 semilla
**Archivo/línea:** `seccion3_resultados.tex:353-354`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

Actual:
```latex
\includegraphics[width=0.7\textwidth]{../figures/final/final_ga_convergence_multiseed.png}
\caption{Convergencia del algoritmo genético: evolución del mejor fitness por generación.}
```

Reemplazo inmediato:
```latex
\includegraphics[width=0.7\textwidth]{../figures/final/final_ga_convergence_multiseed.png}
\caption{Convergencia del algoritmo genético (semilla experimental 10; modo \texttt{standard}, 1 semilla): evolución del mejor fitness por generación.}
```

`<PENDIENTE_FULL>`: usar la figura multiseed generada con las 5 semillas y actualizar caption a “media/rango sobre 5 semillas”; opcionalmente renombrar el archivo a `final_ga_convergence_full.png`.

### D15 — Caption multimétrica contaminado con Coverage Ablation
**Archivo/línea:** `seccion3_resultados.tex:57`  
**Tipo:** Inmediata

Actual:
```latex
\caption{Compromiso Accuracy/F1/reglas/parámetros/latencia por sistema. Macro F1 mejora de 0.9720 a 0.9771 al garantizar cobertura de clases.}
```

Reemplazo:
```latex
\caption{Compromiso entre Accuracy, Macro F1, reglas activas, parámetros y latencia por sistema en Test (K-Fold 5 folds, modo \texttt{standard}, 1 semilla).}
```

La cifra `0.9720 → 0.9771` se traslada al caption/estudio de cobertura (D17).

### D16 — Caption del “boxplot” K-Fold
**Archivo/línea:** `seccion3_resultados.tex:19`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

Actual:
```latex
\caption{Boxplot de Macro F1 en Test por fold para cada familia de modelo. Muestra la distribución y variabilidad del desempeño en cada una de las 5 divisiones de validación cruzada. DT $0.9812 \pm 0.0049$; GA+ANN $0.9809 \pm 0.0040$; GA+ANFIS A/B/C $0.9655/0.9625/0.9506$.}
```

Reemplazo (si se usa el boxplot real generado por `src/paper_figures.py`, `fig01_kfold_boxplot_f1`):
```latex
\caption{Boxplot de Macro F1 en Test por modelo a lo largo de los 5 folds (modo \texttt{standard}, 1 semilla; cada punto es un fold y la caja resume cuartiles). DT $0.9812 \pm 0.0049$; GA+ANN $0.9809 \pm 0.0040$; GA+ANFIS A/B/C $0.9655/0.9625/0.9506$.}
```

Si se mantiene la figura heredada (media $\pm$ desviación estándar agregada):
```latex
\caption{Media de Macro F1 en Test con barra de desviación estándar por modelo (K-Fold 5 folds, modo \texttt{standard}, 1 semilla). DT $0.9812 \pm 0.0049$; GA+ANN $0.9809 \pm 0.0040$; GA+ANFIS A/B/C $0.9655/0.9625/0.9506$.}
```

`<PENDIENTE_FULL>`: regenerar con 25 bloques y actualizar valores.

### D17 — Coverage Ablation: contexto de partición fija y pomegranate
**Archivo/línea:** `seccion3_resultados.tex:64`  
**Tipo:** Inmediata

Actual:
```latex
\caption{Estudio de caso de cobertura por cultivo. Tras la reparación de cobertura, los cultivos yute, granada y arroz recuperan reglas activas (de 3 cultivos sin cobertura a 0).}
```

Reemplazo:
```latex
\caption{Estudio de caso de cobertura por cultivo (partición fija Avance 2, seed=42, fold=0; no K-Fold). Tras la reparación de cobertura, jute, pomegranate y rice pasan de 0 a reglas activas (3 cultivos sin cobertura $\rightarrow$ 0); la figura muestra rice y jute. Macro F1 $0.9720 \rightarrow 0.9771$.}
```

### D18 — Caption del frente de Pareto
**Archivo/línea:** `seccion3_resultados.tex:260`  
**Tipo:** Inmediata

Ver el reemplazo exacto en **D10** (misma línea `:260`). Mantener el eje Y como Macro F1 de Validation y aclarar los 12 puntos evaluados.

### D19 — Tablas de Avance 1/2/ANN: marcar partición fija no comparable con K-Fold
**Archivo/línea:** `seccion3_resultados.tex:71`, `:96`, `:103`, `:128`, `:152`, `:159`  
**Tipo:** Inmediata

Reemplazos de captions:
- Línea 96:
```latex
\caption{Resultados del Avance 2 con partición fija 60/20/20, seed=42 (fuente: results/avance2\_consolidado.csv); no comparables directamente con la evaluación K-Fold de la entrega final.}
```
- Línea 103:
```latex
\caption{Comparativa consolidada de todos los modelos del Avance 2 (partición fija 60/20/20, no K-Fold). Muestra barras comparativas de F1, Accuracy, Reglas y Parámetros entre todas las familias.}
```
- Línea 128:
```latex
\caption{Comparativa de las 7 arquitecturas ANN (Avance 2, partición fija 60/20/20; fuente: results/avance2\_mlp\_tuning.csv). $^*$ Test exploratorio no usado para selección; no comparable directamente con K-Fold.}
```
- Línea 152:
```latex
\caption{Métricas de modelos base (Fase 1/Avance 1, partición fija 60/20/20; fuente: results/baseline\_metrics.csv); no comparables directamente con K-Fold.}
```
- Línea 159:
```latex
\caption{Macro F1 de los 5 modelos base en Test (Avance 1, partición fija 60/20/20). Random Forest es el más preciso, seguido del Árbol de Decisión y SVM.}
```

`seccion3_resultados.tex:71`, reemplazo:
```latex
Durante el Avance 2 se ejecutó una partición fija única 60/20/20 con semilla de partición 42 (no K-Fold; sus resultados no son directamente comparables con la validación cruzada de la entrega final).
```

### D20 — Evolución del GA: precisar modelos y métrica
**Archivo/línea:** `seccion3_resultados.tex:349`  
**Tipo:** Inmediata

Actual:
```latex
Las curvas de aprendizaje comparan el modelo base con el optimizado, mostrando una mejora de aproximadamente 0.027 puntos en Macro F1.
```

Reemplazo:
```latex
Las curvas de aprendizaje comparan MLP Base con GA+ANN: en K-Fold, MLP Base obtiene $0.9542 \pm 0.0110$ y GA+ANN $0.9809 \pm 0.0040$ de Macro F1 en Test, una mejora de $+0.0267$ puntos.
```

### D21 — No comparar Random Forest (Avance 2) contra K-Fold
**Archivo/línea:** `seccion4_discusion.tex:15`  
**Tipo:** Inmediata

Ver reemplazo conjunto con D22 en el bloque siguiente.

### D22 — “Mejor modelo neuro-difuso” no es GA+ANFIS B
**Archivo/línea:** `seccion4_discusion.tex:15`  
**Tipo:** Inmediata

Actual (cubre D21 y D22):
```latex
Aunque Random Forest alcanza una Accuracy de 0.9977 y un Macro F1 de 0.9977, superando ligeramente al mejor modelo neuro-difuso (GA+ANFIS Sistema B con Macro F1 0.9625), el proyecto prioriza la interpretabilidad sobre la precisión bruta. Un modelo de Random Forest funciona como una caja negra: no puede explicarle a un agrónomo por qué recomienda arroz y no maíz. En cambio, ANFIS conserva reglas escritas en lenguaje humano del tipo \enquote{SI el Nitrógeno es Alto Y la Humedad es Alta ENTONCES Arroz}, las cuales pueden leerse y validarse directamente en el campo. Para un agricultor que necesita entender la razón detrás de cada recomendación, un modelo que acierte el 96\% y explique su decisión es preferible a uno que acierte el 99\% sin ofrecer justificación técnica.
```

Reemplazo:
```latex
Random Forest alcanza una Accuracy y un Macro F1 de 0.9977 en la partición fija del Avance 2, no directamente comparable con la evaluación K-Fold. En la entrega final (K-Fold, modo \texttt{standard}), los mayores Macro F1 medios corresponden a Árbol de Decisión ($0.9812 \pm 0.0049$) y GA+ANN ($0.9809 \pm 0.0040$), seguidos por ANFIS sin GA Sistema C ($0.9703 \pm 0.0035$), GA+ANFIS Sistema A ($0.9655 \pm 0.0080$) y GA+ANFIS Sistema B ($0.9625 \pm 0.0078$). Entre los modelos neuro-difusos, ANFIS sin GA C obtiene el mayor F1 medio (154 reglas; 27,202 parámetros), mientras que GA+ANFIS A es el mejor entre los optimizados (28.8 reglas activas; 5,111 parámetros) y GA+ANFIS B representa un compromiso intermedio (44.2 reglas; 7,849 parámetros). El proyecto prioriza la interpretabilidad sobre la precisión bruta: un modelo de Random Forest es una caja negra que no puede explicar por qué recomienda arroz y no maíz, mientras que ANFIS conserva reglas legibles del tipo \enquote{SI el Nitrógeno es Alto Y la Humedad es Alta ENTONCES Arroz}. Para un agricultor que necesita entender la razón detrás de cada recomendación, un modelo que acierte el 96\% y explique su decisión es preferible a uno que acierte el 99\% sin ofrecer justificación técnica.
```

### D23 — Hipótesis H1: alcance y significancia
**Archivo/línea:** `seccion4_discusion.tex:37`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

Actual:
```latex
La hipótesis científica H1 establecía reducir al menos el 40\% de reglas activas perdiendo menos del 2\% en Macro F1. El sistema GA+ANFIS Sistema B cumple plenamente este objetivo: reduce el 59.82\% de reglas activas (110 $\rightarrow$ 44.2) y el 59.6\% de parámetros entrenables (19,430 $\rightarrow$ 7,849), con una pérdida media de apenas -0.14 pp en Accuracy (0.9641 $\rightarrow$ 0.9627) y -0.13 pp en Macro F1 (0.9638 $\rightarrow$ 0.9625), manteniendo 0 clases sin cobertura en todos los folds. En el Sistema A, incluso se mejora el Accuracy en +4.73 pp (0.9186 $\rightarrow$ 0.9659) usando solo 28.8 reglas, menos que las 34 hojas del Árbol de Decisión.
```

Reemplazo:
```latex
La hipótesis científica H1 establecía reducir al menos el 40\% de reglas activas perdiendo menos del 2\% en Macro F1. En el modo \texttt{standard} (1 semilla, 5 folds), GA+ANFIS Sistema B cumple en media el criterio numérico: reduce el 59.82\% de reglas activas (110 $\rightarrow$ 44.2) y el 59.6\% de parámetros entrenables (19,430 $\rightarrow$ 7,849), con una pérdida media de -0.14 pp en Accuracy (0.9641 $\rightarrow$ 0.9627) y -0.13 pp en Macro F1 (0.9638 $\rightarrow$ 0.9625); el resumen K-Fold reporta 0 clases sin cobertura. Este cumplimiento es descriptivo: con 5 bloques, los contrastes Wilcoxon pareados no alcanzan el nivel 0.05 ($p\ge0.0625$). En el Sistema A, la optimización mejora el Accuracy en +4.73 pp (0.9186 $\rightarrow$ 0.9659) y el Macro F1 en +4.85 pp (0.9170 $\rightarrow$ 0.9655) usando solo 28.8 reglas, menos que las 34 hojas del Árbol de Decisión.
```

`<PENDIENTE_FULL>`: actualizar con 5 semillas/25 bloques y los contrastes de `full`; sustituir “en media” por el resultado agregado definitivo y añadir si Wilcoxon alcanza 0.05.

### D24 — Procedencia de 1-NN (0.9864) y equivalencia en frío (0.0000003)
**Archivo/línea:** `seccion4_discusion.tex:27` y `:30`  
**Tipo:** Inmediata

Línea 27, actual:
```latex
\item \textbf{Techo del problema (1-NN):} un modelo trivial de vecino más cercano acierta 0.9864 en Test, demostrando que las fronteras entre cultivos están bien definidas en los datos.
```

Reemplazo:
```latex
\item \textbf{Techo del problema (1-NN, Avance 2 con partición fija 60/20/20):} un modelo trivial de vecino más cercano acierta 0.9864 en Test en esa fase; este valor procede de \texttt{docs/10}--\texttt{docs/11} y no de los artefactos \texttt{results/final\_*}, por lo que no constituye una cota bajo K-Fold.
```

Línea 30, actual:
```latex
\item \textbf{Equivalencia en frío:} ANFIS sin entrenar replica al FIS Puro con una diferencia máxima de puntajes de 0.0000003, validando que la arquitectura es correcta.
```

Reemplazo:
```latex
\item \textbf{Equivalencia en frío (Avance 2, partición fija):} ANFIS sin entrenar replica al FIS Puro con una diferencia máxima de puntajes de 0.0000003; es una verificación de implementación de esa fase y no evidencia K-Fold.
```

`<PENDIENTE_FULL>` (opcional): si se recalcula 1-NN o la equivalencia en frío bajo K-Fold, guardar CSV en `results/` y citar el nuevo artefacto.

### D25 — Reencuadre de los “cinco controles” anti-fuga
**Archivo/línea:** `seccion4_discusion.tex:23` y `:33`  
**Tipo:** Inmediata

Línea 23, actual:
```latex
Para demostrar científicamente que los resultados son legítimos y no producto de una fuga de datos, se aplicaron cinco pruebas de auditoría:
```

Reemplazo:
```latex
Para respaldar la integridad metodológica se aplicaron controles de integridad y cordura; no todos constituyen una prueba directa contra fuga de datos:
```

Línea 33, actual:
```latex
Estas pruebas confirman que los resultados reportados son reproducibles y no están inflados por fugas de datos.
```

Reemplazo:
```latex
Estos controles respaldan la reproducibilidad y la cordura del sistema. El argumento principal contra fuga de datos es el diseño de validación cruzada K-Fold estratificada, con escaladores ajustados solo en Train y Test aislado por fold; los puntos 2 y 5 proceden del Avance 2 (partición fija) y no constituyen evidencia K-Fold.
```

### D26 — Sobreajuste en Sistema C: hipótesis, no hecho
**Archivo/línea:** `seccion4_discusion.tex:19`  
**Tipo:** Inmediata

Actual:
```latex
El Sistema C (7 términos lingüísticos, 154 reglas) presenta más parámetros y mayor complejidad estructural que el Sistema B (5 términos, 110 reglas). En la entrega final, el Sistema C de ANFIS sin GA obtuvo un Macro F1 de $0.9703 \pm 0.0035$, ligeramente superior al $0.9638 \pm 0.0106$ del Sistema B. Sin embargo, al aplicar optimización genética sobre el Sistema C (GA+ANFIS C), el desempeño cae a $0.9506 \pm 0.0139$, inferior al de los sistemas A y B optimizados. Esto se debe a que optimizar un cromosoma de 255 genes con 154 reglas dificulta la búsqueda evolutiva y puede provocar sobreajuste: más reglas dan mayor capacidad para memorizar detalles específicos del entrenamiento, incluido el ruido, lo que puede mejorar Train pero empeorar Test. La evidencia muestra que una mayor complejidad no siempre implica mejor precisión.
```

Reemplazo:
```latex
El Sistema C (7 términos lingüísticos, 154 reglas) presenta más parámetros y mayor complejidad estructural que el Sistema B (5 términos, 110 reglas). En la entrega final, el Sistema C de ANFIS sin GA obtuvo un Macro F1 de $0.9703 \pm 0.0035$, superior al $0.9638 \pm 0.0106$ del Sistema B. Sin embargo, al aplicar optimización genética sobre el Sistema C (GA+ANFIS C), el desempeño cae a $0.9506 \pm 0.0139$, inferior al de los sistemas A y B optimizados. Una explicación plausible es que optimizar un cromosoma de 255 genes con 154 reglas dificulta la búsqueda evolutiva y puede favorecer el sobreajuste: más reglas permiten memorizar detalles del entrenamiento, incluido el ruido. Esta hipótesis no se contrasta directamente con los artefactos actuales; además, el ANFIS sin GA C obtiene el mejor F1 medio de su familia, por lo que mayor complejidad no implica siempre peor precisión.
```

### D27 — Cifras históricas del modo rápido / Avance 2 en Introducción
**Archivo/línea:** `seccion1_introduccion.tex:130`  
**Tipo:** Inmediata

Actual:
```latex
Se probó en el modo rápido de desarrollo, donde se redujo el 59\% de reglas (de 110 a 45) con una pérdida mínima de precisión, y en el Avance 2 donde se llegó al 61\% de reducción (de 110 a 43 reglas) perdiendo solo 1.4 puntos de Macro F1.
```

Reemplazo:
```latex
Como antecedente histórico del desarrollo (Avance 1/2 con partición fija 60/20/20; no comparable directamente con K-Fold), en el modo rápido se redujo el 59\% de reglas (de 110 a 45) y en el Avance 2 se alcanzó el 61\% de reducción (de 110 a 43 reglas) con una pérdida de 1.4 puntos de Macro F1. Estos valores provienen de \texttt{docs/11} y \texttt{results/avance2\_consolidado.csv}, no de \texttt{results/final\_*}.
```

### D28 — README y documentación: CLI restaurado y estado de `full`
**Archivo/línea:** `README.md:84`, `:147-156`, `:190`; `docs/09_metodologia_y_procedimiento.md`; `docs/14_entrega_final_kfold_auditoria.md`  
**Tipo:** Inmediata + `<PENDIENTE_FULL>`

`README.md:84`, actual:
```markdown
> El presupuesto oficial (`--mode full`: 5 semillas, `pop=30`, `gen=50`) está implementado y disponible; la tabla corresponde al modo `standard` (5 folds, 1 semilla, `pop/gen=15`) que ejecuta el cuaderno `03` para ser reproducible en un portátil. Los tests de Wilcoxon con 5 pares no alcanzan significancia (p = 0.0625); Friedman sí detecta diferencias globales (p = 0.000383).
```

Reemplazo:
```markdown
> El presupuesto oficial (`--mode full`: 5 semillas, `pop=30`, `gen=50`) está restaurado y disponible en `run_final_experiments.py`; la tabla anterior corresponde al modo `standard` (5 folds, 1 semilla, `pop/gen=15`) ejecutado por el cuaderno `03`. La corrida `full` está en ejecución `<PENDIENTE_FULL>`: sus resultados se actualizarán en el reporte cuando termine. Con los 5 bloques de `standard`, los tests de Wilcoxon con 5 pares no alcanzan significancia (p = 0.0625); Friedman sí detecta diferencias globales (p = 0.000383).
```

`README.md:147-156`: los comandos ya son válidos con la CLI restaurada; añadir tras el bloque:
```markdown
> Nota: la corrida `--mode full --tag full` se ejecuta sobre checkpoints en `results/final_runs_full.json`; no borrar ni reemplazar este archivo mientras esté en curso. Los resultados definitivos se incorporarán al reporte al finalizar.
```

`README.md:190`, actual:
```markdown
- [x] Modo `full` implementado (`pop=30`, `gen=50`, semillas `10, 20, 30, 40, 50`) y reanudable por checkpoint.
```

Reemplazo:
```markdown
- [x] Modo `full` implementado (`pop=30`, `gen=50`, semillas `10, 20, 30, 40, 50`) y reanudable por checkpoint (corrida en curso; resultados `<PENDIENTE_FULL>`).
```

`docs/09_metodologia_y_procedimiento.md` y `docs/14_entrega_final_kfold_auditoria.md`: sustituir las menciones a que el CLI no existe o que `full` es solo trabajo futuro por “CLI restaurada en `run_final_experiments.py`; `full` en ejecución/resultados pendientes hasta finalizar”. En `docs/15_curaduria_figuras_reporte.md`, marcar las figuras/tablas nuevas de `paper/` como vigentes cuando se regeneren con `--tag full`.

`<PENDIENTE_FULL>`: al finalizar la corrida, actualizar README:84 y docs con los resultados definitivos y retirar el marcador.

---

## 2. Bloque `<PENDIENTE_FULL>` (no completar hasta finalizar la corrida)

Corrida activa: `tmux nf-full` → `uv run python run_final_experiments.py --mode full --tag full`; checkpoint en `results/final_runs_full.json`; log en `/tmp/opencode/full_run.log`. No lanzar otra corrida ni modificar los artefactos `standard` o `*_full.json` parciales.

Cuando termine (389 runs esperados; al cierre de esta revisión: 201 runs y en progreso):

1. Comprobar que `final_runs_full.json` tenga 389 runs y que `results/final_*_full.csv` existan.
2. Ejecutar la generación de figuras/tablas (no lanzar hasta que no haya corrida activa para no competir por CPU):
   ```bash
   uv run python src/paper_figures.py --tag full
   ```
   Salidas esperadas: 11 figuras × 3 formatos en `paper/figures/` y 3 `.tex` en `paper/tables/`.
3. Sustituir `<PENDIENTE_FULL>` en:
   - **D1**: `p` de Friedman/Wilcoxon y `n_blocks = 25`; indicar si algún Wilcoxon alcanza 0.05.
   - **D2/D4/D23**: confirmar 5 semillas y resultados agregados (25 bloques) en Abstract, `seccion2:168`, `seccion3:9`, `seccion4:37`.
   - **D3**: tiempo total real de la corrida completa.
   - **D14**: figura/caption multiseed real (5 semillas).
   - **D16**: cajas con 25 valores por modelo; actualizar cifras DT/GA+ANN/GA+ANFIS A/B/C.
   - **Tabla comparativa del reporte** (`seccion3_resultados.tex:31-45`): reemplazar medias $\pm$ std de `standard` por las de `full` (o añadir una columna/versión `full`).
   - **Tablas maestras `paper/tables/tabla_M1_comparativa_maestra.tex` y `tabla_M2_pareto_significancia.tex`**: se regeneran automáticamente con tag `full`; verificar que las notas dinámicas reflejen 25 bloques.
   - **D28**: estado final del README y docs; retirar “en ejecución” y colocar resultados.
4. No reemplazar los valores de Pareto/ablación por los de `full` sin verificarlos: el frente de Pareto y la ablación del código usan seed=10/fold=1 (o el fold de referencia que reporte el artefacto); en `full` pueden regenerarse y hay que releer `final_pareto_front_full.csv` y `final_rule_ablation_report_full.csv` antes de tocar cifras.

---

## 3. Referencias rápidas verificadas (`standard`)

- `results/final_summary_mean_std.csv`: 15 modelos, `n_runs=5`.
- `results/final_statistical_tests.csv`: Friedman $p=3.83\times10^{-4}$ ($n=5$); 7 Wilcoxon con $p\in[0.0625,0.625]$, todos `significant_0.05=False`.
- `results/final_pareto_front.csv`: 12 filas (A/B/C × 4 pesos), Validation, seed=10, fold=1. B con 0.75/0.15/0.10: 46 reglas, Val 0.9585, Test 0.9467.
- `results/final_rule_ablation_report.csv`: 144 filas; A seed=10 fold=1; B/C seed=10 fold=4. Máximos: A 0.101294 (R60, rice); B 0.063547 (R15, chickpea); C 0.063194 (R74, lentil). Marginales no exactamente nulos.
- `results/final_falsas_alarmas_por_cultivo.csv` y `final_auditoria_aciertos_fallas_por_cultivo.csv`: 1 fold auditado; Kappa/MCC solo derivables para los 3 modelos B.
- `results/final_runs_final_standard.json`: Coverage Ablation (seed=42, fold=0): Macro F1 0.9720→0.9771, `uncovered 3→0` (jute, pomegranate, rice).
- `results/final_runs_full.json`: 201 runs al 2026-12-20 (parcial; no tocar).
