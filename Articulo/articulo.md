# Sistema neuro-difuso híbrido optimizado con algoritmos genéticos para la recomendación interpretable de cultivos

> **Versión Markdown de trabajo.** Este archivo es la versión en Markdown del
> artículo (espejo fiel de `articulo.tex` + `src/`). Los agentes pueden editar
> aquí el contenido y después reconvertirlo a LaTeX. Convenciones:
> - Citas: `[@clave]` (claves de `referencias.bib`).
> - Matemáticas: `$...$` en línea y `$$...$$` en bloque.
> - Tablas: tablas de pipe de Markdown.
> - Figuras: bloque `Figura N.` con la ruta del archivo en `figures/`.
> - Marcadores `<PENDIENTE_FULL>`: completar al terminar la corrida `full`.

**Autores (placeholder — doble ciego en el envío):** Nombre Apellido A · Nombre Apellido B · Nombre Apellido C

**Afiliación:** Universidad Tecnológica de la Mixteca, Huajuapan de León, Oaxaca, México.
**Director:** Dr. Arturo Téllez Velázquez. *(Completar ORCID y correos en la cámara-lista.)*

---

## Resumen

La recomendación agrícola basada en aprendizaje automático suele operar como una caja negra: predice el cultivo óptimo pero no explica por qué lo hace, lo que limita su adopción por parte de quienes deben validar la decisión en el campo. Este trabajo presenta un sistema híbrido de computación flexible que integra redes neuronales artificiales, sistemas difusos tipo Takagi–Sugeno y algoritmos genéticos (PyGAD) para recomendar uno de veintidós cultivos a partir de siete variables edafoclimáticas en sus unidades físicas reales. El sistema evalúa quince configuraciones de modelos bajo validación cruzada K-Fold estratificada de cinco divisiones, con un protocolo que aísla el conjunto de prueba y ajusta los escaladores exclusivamente en entrenamiento. Los resultados muestran que el sistema neuro-difuso optimizado genéticamente (GA+ANFIS) alcanza un Macro F1 de 0.9625 en el conjunto de prueba, reduciendo casi el sesenta por ciento (59.82 %) las reglas activas respecto al sistema sin optimización, con una pérdida mínima de precisión. Un análisis de interpretabilidad mediante ablación de reglas e importancia de permutación confirma que unas pocas reglas críticas sostienen el desempeño, y que las confusiones residuales ocurren entre cultivos agronómicamente vecinos. El frente de Pareto y las pruebas estadísticas (Friedman) evidencian un compromiso cuantificable entre precisión, interpretabilidad y complejidad estructural.

**Palabras clave:** Computación flexible · Sistemas difusos · Redes neuronales artificiales · Algoritmos genéticos · ANFIS & PyGAD · Recomendación de cultivos · Explicabilidad (XAI).

---

## 1. Introducción

La selección del cultivo adecuado para una parcela dada depende de la interacción entre las condiciones edafoclimáticas del suelo y los requisitos agronómicos de cada especie. Tradicionalmente, esta decisión se apoya en la experiencia del productor o en recomendaciones generales que no capturan la especificidad de cada terreno. En la actualidad, el aprendizaje automático ofrece herramientas para predecir el cultivo más adecuado a partir de variables físicas medibles; sin embargo, la mayoría de estos modelos funcionan como cajas negras: entregan una respuesta sin explicar por qué se llegó a ella [@cropdataset]. Para un agrónomo no basta con saber *qué* cultivo se recomienda, sino comprender *por qué*, qué variables influyeron y bajo qué condiciones se aplica la recomendación. Esta opacidad limita la adopción de sistemas inteligentes de apoyo a la decisión en el campo.

La *computación flexible* (soft computing) aborda precisamente esta tensión entre precisión y explicabilidad mediante el manejo de la imprecisión y la incertidumbre. Tres de sus pilares son directamente relevantes para la recomendación de cultivos: las redes neuronales artificiales (ANN), capaces de modelar relaciones no lineales a partir de datos; los sistemas difusos, que razonan con etiquetas lingüísticas interpretables del tipo "SI … ENTONCES …" [@zadeh1965fuzzy; @takagi1985fuzzy]; y los algoritmos genéticos (AG), metaheurísticas de optimización inspiradas en la selección natural [@gad2024pygad]. El sistema híbrido neuro-difuso ANFIS (*Adaptive-Network-based Fuzzy Inference System*) combina los dos primeros pilares: conserva reglas difusas legibles pero ajusta sus parámetros internos con aprendizaje automático [@jang1993anfis].

En este trabajo se desarrolla, evalúa y explica un sistema híbrido de computación flexible que integra de forma obligatoria los tres pilares —ANN, sistemas difusos y algoritmos genéticos— para recomendar uno de veintidós cultivos a partir de siete variables edafoclimáticas (nitrógeno, fósforo, potasio, temperatura, humedad, pH y precipitación) expresadas en sus unidades físicas reales. El sistema se evalúa sobre el *Crop Recommendation Dataset* [@cropdataset], de 2 200 parcelas balanceadas, mediante validación cruzada K-Fold estratificada de cinco divisiones con un protocolo que aísla el conjunto de prueba y ajusta los escaladores exclusivamente en el conjunto de entrenamiento.

Las contribuciones principales de este artículo son:

- Un sistema neuro-difuso evolutivo (ANFIS + PyGAD) que optimiza simultáneamente los hiperparámetros de entrenamiento, la geometría de las funciones de membresía y la selección/poda de reglas mediante un cromosoma de tres bloques y una función de aptitud multiobjetivo.
- Una comparación sistemática de quince configuraciones de modelos (bases convencionales, red neuronal, sistema difuso puro, híbrido sin optimización e híbrido optimizado) bajo el mismo protocolo K-Fold.
- Un análisis de interpretabilidad (XAI) con ablación *leave-one-rule-out*, importancia de permutación y extracción de reglas legibles, que cuantifica qué reglas sostienen el desempeño.
- Un frente de Pareto y pruebas estadísticas no paramétricas (Friedman y Wilcoxon) que evidencian el compromiso cuantificable entre precisión, interpretabilidad y complejidad estructural.

El resto del artículo se organiza así: la Sección 2 revisa trabajos relacionados; la Sección 3 describe el dataset, los modelos y el procedimiento; la Sección 4 presenta los resultados y el análisis de interpretabilidad; la Sección 5 discute los hallazgos; y la Sección 6 concluye.

---

## 2. Trabajos Relacionados

### 2.1 Recomendación de cultivos y modelos neuro-difusos

El *Crop Recommendation Dataset* [@cropdataset] se ha convertido en un banco de pruebas habitual para la recomendación agrícola: 2 200 registros balanceados de veintidós cultivos con siete variables edafoclimáticas. Sobre él se han reportado clasificadores convencionales —desde regresión logística y árboles hasta Random Forest, SVM y redes neuronales— con precisiones superiores al 99 % en particiones fija 80/20 [@cropdataset], pero mayoritariamente en modelos de caja negra y protocolos de partición única que no controlan la variabilidad del muestreo.

Los sistemas difusos aportan interpretabilidad intrínseca mediante reglas lingüísticas. En el dominio agrícola se han propuesto sistemas de recomendación con lógica difusa [@fuzzy_crop_2020] y modelos neuro-difusos ANFIS para predicción de rendimiento y clasificación de cultivos. Jang [@jang1993anfis] estableció la arquitectura ANFIS y su aprendizaje híbrido. Trabajos recientes combinan ANFIS con metaheurísticas —como un esquema ANFIS–SVM optimizado con el algoritmo Puma [@anfis_svm_po]— mejorando la precisión, pero sin explicitar por lo general el compromiso entre número de reglas, parámetros y explicabilidad que interesa a un agrónomo.

### 2.2 Optimización evolutiva y explicabilidad

Los algoritmos genéticos se han aplicado a la zonificación y optimización de cultivos, y los sistemas difusos evolutivos se han propuesto como herramientas de inteligencia artificial explicable [@fernandez2019xai]. La biblioteca PyGAD [@gad2024pygad] facilita implementar AG con optimización multiobjetivo, adecuada para ajustar conjuntamente parámetros y estructura de un sistema neuro-difuso. En cuanto a la explicabilidad, las técnicas post-hoc como SHAP [@lundberg2017shap] atribuyen importancia a las variables de modelos de caja negra, pero no entregan reglas legibles; los sistemas difusos ofrecen, en cambio, explicabilidad *ante-hoc*. Este trabajo articula ambas nociones y, a diferencia de los enfoques anteriores, integra los tres pilares de la computación flexible en un único sistema evaluado bajo K-Fold con aislamiento del conjunto de prueba, cuantificando el compromiso precisión–interpretabilidad–complejidad mediante un frente de Pareto y pruebas estadísticas.

---

## 3. Metodología

Esta sección describe el dataset, los modelos evaluados y el procedimiento experimental. El objetivo es desarrollar, entrenar y evaluar de forma independiente los tres pilares de la computación flexible y después integrarlos en un sistema híbrido neuro-difuso evolutivo, garantizando comparabilidad entre modelos y evitando fugas de datos.

### 3.1 Dataset y particionamiento

El *Crop Recommendation Dataset* [@cropdataset] contiene 2 200 registros distribuidos equitativamente en 22 clases (100 muestras por cultivo), sin valores nulos ni duplicados. Las siete variables de entrada se definen sobre universos de discurso $U$ fijos, expresados en unidades físicas reales para preservar la interpretabilidad agronómica (Cuadro 1).

**Cuadro 1.** Universos de discurso para las siete variables edafoclimáticas.

| Variable | Unidad | Universo $U$ |
|:---|:---:|:---:|
| Nitrógeno (N) | kg/ha | $[0, 140]$ |
| Fósforo (P) | kg/ha | $[5, 145]$ |
| Potasio (K) | kg/ha | $[5, 205]$ |
| Temperatura | °C | $[8.0, 45.0]$ |
| Humedad | % | $[14.0, 100.0]$ |
| pH | pH | $[3.5, 10.0]$ |
| Precipitación | mm | $[20.0, 300.0]$ |

Para la evaluación final se aplicó validación cruzada K-Fold estratificada con cinco divisiones (`StratifiedKFold`, `n_splits=5`, `random_state=42`). En cada fold se genera una partición interna de aproximadamente 1 320 muestras de entrenamiento (60 %), 440 de validación (20 %) y 440 de prueba (20 %), estratificada para mantener la proporción de las 22 clases. El escalador `MinMaxScaler` y la generación de reglas mediante K-Means se ajustan exclusivamente sobre el entrenamiento interno de cada fold; el conjunto de prueba se consulta una sola vez al final de cada iteración, nunca durante el entrenamiento ni la selección de modelos. Los resultados se agregan como media y desviación estándar ($\mu \pm \sigma$) sobre los cinco folds.

*Nota sobre las semillas.* La semilla de partición K-Fold es 42; la semilla experimental es 10 en el modo `standard` (una semilla) y cinco semillas en el modo `full`. Los resultados reportados corresponden al modo `standard`; la corrida `full` está en ejecución y sus cifras agregadas se marcarán como `<PENDIENTE_FULL>`.

### 3.2 Modelos evaluados

Se comparan quince configuraciones de modelos agrupadas en cinco familias:

- **Bases convencionales:** Árbol de Decisión (34 hojas) y Random Forest, como referencia de complejidad y precisión.
- **Red neuronal:** MLP base (`CropMLP`) con capas densas de 64 y 32 neuronas, dropout 0.2 y capa de salida de 22 neuronas con activación `Softmax`, entrenada con `Adam` y `CrossEntropyLoss`; y su variante optimizada por AG (GA+ANN).
- **Sistema difuso puro (FIS):** sistemas Sugeno de orden 0 sin entrenamiento, con tres granularidades: A (3 términos, 66 reglas), B (5 términos, 110 reglas) y C (7 términos, 154 reglas). Las reglas se generan por K-Means por cultivo sobre los datos de entrenamiento.
- **Híbrido sin optimización (ANFIS):** red neuro-difusa de cinco capas entrenada solo por gradiente (`Adam`), con todas sus reglas activas.
- **Híbrido optimizado (GA+ANFIS / GA+FIS):** arquitectura neuro-difusa con hiperparámetros, geometría de funciones de membresía y selección/poda de reglas optimizados evolutivamente con PyGAD.

En el FIS y el ANFIS las siete variables se usan en sus unidades físicas originales dentro de $U$; en la MLP y las bases se aplica `MinMaxScaler` ajustado solo en entrenamiento.

### 3.3 Arquitectura del sistema neuro-difuso (ANFIS)

El ANFIS se implementa como una red neuronal de cinco capas en PyTorch (CPU) que envuelve las reglas del FIS puro: (1) **fuzzificación**, que traduce las siete variables en grados de membresía mediante campanas gaussianas $\mu(x)=\exp\left(-\frac{(x-c)^2}{2\sigma^2}\right)$; (2) **reglas**, que calculan la fuerza de disparo de cada regla como el producto de los siete grados en espacio logarítmico (evitando subdesbordamiento); (3) **máscara de poda y normalización**, con una máscara binaria $m_r\in\{0,1\}$ y fuerzas normalizadas $\bar{w}_r = m_r w_r / (\sum_k m_k w_k + \epsilon)$; (4) **consecuentes**, donde cada regla activa aporta un puntaje por cultivo; y (5) **softmax**, que convierte los 22 logits en probabilidades. A diferencia del FIS puro, los centros y anchos de las campanas no están fijos: se entrenan con `Adam` durante 30 épocas, adaptando las reglas a los datos sin destruir su estructura interpretable.

### 3.4 Algoritmo genético y función de aptitud

El algoritmo genético, implementado con PyGAD [@gad2024pygad], optimiza simultáneamente tres componentes mediante un cromosoma de tres bloques: (1) hiperparámetros de entrenamiento (tasa de aprendizaje, tamaño de lote y regularización L2); (2) geometría de las funciones de membresía (centros $c_{ij}$ y desviaciones $\sigma_{ij}$ de las campanas gaussianas); y (3) selección/poda de reglas (vector binario $R_{\text{active}} \in \{0,1\}^{N_{\text{init}}}$). Para el sistema B el cromosoma tiene 183 genes ($3 + 70 + 110$); los sistemas A y C escalan a 111 y 255 genes respectivamente.

La función de aptitud se evalúa exclusivamente en el conjunto de validación y combina precisión, ahorro de reglas y ahorro de parámetros, con una penalización por cromosomas inválidos:

$$
\text{fitness} = w_1 F1_{\text{val}}
+ w_2\left(1 - \frac{R_{\text{act}}}{R_{\text{tot}}}\right)
+ w_3\left(1 - \frac{TP - TP_{\min}}{TP_{\max} - TP_{\min}}\right)
- 100.0\, P_{\text{invál}}
$$

con $w_1 = 0.75$, $w_2 = 0.15$, $w_3 = 0.10$ y $P_{\text{invál}}$ una penalización de $-100.0$ si el cromosoma viola restricciones estructurales (centros desordenados, anchos fuera de rango o cero reglas activas). Se aplica reparación geométrica que garantiza el orden monotónico de los centros por variable, respeta los límites de $U$, impone una desviación mínima $\sigma_{\min}$ y asegura al menos una regla activa ($\sum m_r \geq 1$). Los operadores evolutivos son selección por torneo ($K=3$), elitismo de los dos mejores individuos, cruce uniforme y mutación adaptativa (25 % → 5 %).

### 3.5 Protocolo de evaluación y métricas

Cada modelo se entrena exclusivamente en el entrenamiento interno del fold; el ajuste de hiperparámetros y el fitness del AG se calculan solo en validación; y el desempeño final se reporta una única vez en prueba. Las métricas son *Accuracy* y *Macro F1*, junto con el número de reglas activas, los parámetros entrenables, el tiempo de inferencia y la memoria. Para la comparación estadística se aplican pruebas no paramétricas: Friedman global y Wilcoxon pareado sobre los bloques fold×semilla. Adicionalmente se utilizan la importancia de permutación y la ablación *leave-one-rule-out* para el análisis de interpretabilidad.

---

## 4. Resultados

El Cuadro 2 resume el desempeño de las quince configuraciones en el conjunto de prueba bajo validación cruzada K-Fold (cinco divisiones, modo `standard`: una semilla experimental); las cifras dependientes de la corrida `full` se marcarán como `<PENDIENTE_FULL>`.

**Cuadro 2.** Comparativa maestra de modelos (K-Fold): rendimiento Test, tamaño y coste de inferencia. *(Fuente: `results/final_summary_mean_std.csv`, modo `standard`.)*

| Modelo | $n$ | Accuracy Test | Macro F1 Test | Reglas act. | Parámetros | Inf. (ms) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| MLP Base | 5 | 0.9546 ± 0.0109 | 0.9542 ± 0.0110 | — | 3318 ± 0 | 0.0004 |
| Decision Tree | 5 | 0.9813 ± 0.0049 | 0.9812 ± 0.0049 | 34.0 ± 0.0 | 34 ± 0 | 0.0003 |
| GA+ANN | 5 | 0.9809 ± 0.0040 | 0.9809 ± 0.0040 | — | 4867 ± 2138 | 0.0006 |
| FIS Puro A | 5 | 0.6964 ± 0.0108 | 0.6635 ± 0.0116 | 66.0 ± 0.0 | 1494 ± 0 | 0.0030 |
| ANFIS sin GA A | 5 | 0.9186 ± 0.0129 | 0.9170 ± 0.0132 | 66.0 ± 0.0 | 11658 ± 0 | 0.0012 |
| GA+FIS A | 5 | 0.6114 ± 0.0182 | 0.5700 ± 0.0235 | 33.0 ± 1.5 | 768 ± 34 | 0.0013 |
| GA+ANFIS A | 5 | 0.9659 ± 0.0078 | 0.9655 ± 0.0080 | 28.8 ± 2.3 | 5111 ± 407 | 0.0008 |
| FIS Puro B | 5 | 0.9341 ± 0.0048 | 0.9331 ± 0.0050 | 110.0 ± 0.0 | 2490 ± 0 | 0.0044 |
| ANFIS sin GA B | 5 | 0.9641 ± 0.0104 | 0.9638 ± 0.0106 | 110.0 ± 0.0 | 19430 ± 0 | 0.0015 |
| GA+FIS B | 5 | 0.8418 ± 0.0159 | 0.8368 ± 0.0165 | 69.0 ± 8.2 | 1588 ± 180 | 0.0029 |
| GA+ANFIS B | 5 | 0.9627 ± 0.0081 | 0.9625 ± 0.0078 | 44.2 ± 4.6 | 7849 ± 813 | 0.0010 |
| FIS Puro C | 5 | 0.9445 ± 0.0060 | 0.9442 ± 0.0061 | 154.0 ± 0.0 | 3486 ± 0 | 0.0066 |
| ANFIS sin GA C | 5 | 0.9705 ± 0.0032 | 0.9703 ± 0.0035 | 154.0 ± 0.0 | 27202 ± 0 | 0.0017 |
| GA+FIS C | 5 | 0.8682 ± 0.0357 | 0.8634 ± 0.0381 | 71.2 ± 18.3 | 1664 ± 402 | 0.0032 |
| GA+ANFIS C | 5 | 0.9509 ± 0.0135 | 0.9506 ± 0.0139 | 71.4 ± 9.2 | 12664 ± 1615 | 0.0012 |

*Notas:* K-Fold estratificado de 5 folds; $n$ es el número de runs por modelo (5 en `standard` con 1 semilla; 25 en `full` con 5 semillas). Accuracy y Macro F1 como media ± desviación estándar. Inf. es el tiempo medio de inferencia por muestra. Las métricas de Cohen $\kappa$, MCC y de parsimonia (F1/100 parámetros, F1/regla) se omiten por espacio y se describen en el texto.

**Figura 1.** Macro F1 en Test por modelo a lo largo de los cinco folds (media ± desviación estándar; modo `standard`, una semilla). El Árbol de Decisión (0.9812 ± 0.0049) y GA+ANN (0.9809 ± 0.0040) encabezan la comparativa; GA+ANFIS A/B/C alcanza 0.9655/0.9625/0.9506.
![Figura 1: Macro F1 en Test por modelo](figures/fig01_kfold_boxplot_f1.pdf)

### 4.1 Comparativa general de modelos

Las bases convencionales (Árbol de Decisión) y la red neuronal optimizada (GA+ANN) alcanzan los mayores Macro F1 medios (0.9812 y 0.9809), seguidos de cerca por los sistemas neuro-difusos. Entre los modelos interpretables, el ANFIS sin GA obtiene un Macro F1 creciente con la granularidad: Sistema A $0.9170 \pm 0.0132$, Sistema B $0.9638 \pm 0.0106$ y Sistema C $0.9703 \pm 0.0035$; el Sistema C logra el mejor F1 medio de su familia a costa de más reglas (154) y parámetros (27 202). La optimización genética reduce sustancialmente la estructura: GA+ANFIS A pasa de 66 a $28.8 \pm 2.3$ reglas y mejora la precisión ($0.9170 \rightarrow 0.9655$), GA+ANFIS B de 110 a $44.2 \pm 4.6$ reglas con pérdida mínima ($0.9638 \rightarrow 0.9625$), y GA+ANFIS C de 154 a $71.4 \pm 9.2$ reglas con una caída apreciable ($0.9703 \rightarrow 0.9506$).

Los sistemas difusos puros (FIS) sin entrenamiento obtienen desempeños muy inferiores (Sistema A 0.6635, Sistema B 0.9331, Sistema C 0.9442), lo que evidencia el valor del entrenamiento neuronal del ANFIS; la optimización genética aplicada directamente al FIS puro (GA+FIS) no lo recupera (Sistema B 0.8368).

### 4.2 Frente de Pareto y pruebas estadísticas

La Figura 2 presenta el frente de Pareto entre Macro F1 de *validación* y número de reglas activas, para los sistemas A, B y C con cuatro combinaciones de pesos de la función de aptitud (`seed=10`, `fold=1`; 12 puntos). La frontera se define únicamente entre esos puntos evaluados; el punto de GA+ANFIS B con pesos 0.75/0.15/0.10 (46 reglas; Macro F1 de validación 0.9585) se encuentra en la frontera no dominada dentro de ese conjunto.

**Figura 2.** Frente de Pareto por sistema A, B y C con cuatro combinaciones de pesos (`seed=10`, `fold=1`; 12 puntos). El eje Y corresponde al Macro F1 de *validación*. Los puntos de la frontera superior izquierda no están dominados dentro de este conjunto evaluado.
![Figura 2: Frente de Pareto](figures/fig02_pareto_front_ABC.pdf)

En cuanto a las pruebas estadísticas, el test de Friedman global detecta diferencias significativas entre al menos dos de las familias comparadas ($p = 3.83 \times 10^{-4}$, cinco bloques), mientras que los contrastes Wilcoxon pareados no alcanzan el nivel 0.05 con cinco bloques ($p \in [0.0625, 0.625]$), dado que con cinco pares el valor $p$ mínimo posible es 0.0625. La corrida `full` (25 bloques fold×semilla) aumentaría la potencia de Wilcoxon.

### 4.3 Optimización genética: poda de reglas y cobertura por cultivo

La optimización genética aplica una máscara binaria que apaga las reglas que no aportan al desempeño en validación y reconfigura la geometría de las campanas gaussianas de forma asimétrica; la poda es selectiva y no uniforme entre cultivos. Además, puede apagar todas las reglas de un cultivo, dejándolo sin cobertura, por lo que se implementó una reparación que reactiva al menos una regla por clase. El Cuadro 3 muestra un estudio de caso sobre la partición fija del Avance 2 (`seed=42`; no K-Fold): tras la reparación, los cultivos *jute*, *pomegranate* y *rice* pasan de cero a reglas activas, y el Macro F1 global mejora de 0.9720 a 0.9771.

**Cuadro 3.** Estudio de caso de cobertura por cultivo (partición fija Avance 2, `seed=42`; no K-Fold). Reparación de cobertura con prioridad de clúster.

| Cultivo | Reglas antes | Reglas después | F1 antes | F1 después |
|:---|:---:|:---:|:---:|:---:|
| *rice* (arroz) | 0 | 1 | 0.8000 | 0.9744 |
| *jute* (yute) | 0 | 1 | 0.7097 | 0.9756 |
| *pomegranate* (granada) | 0 | 1 | 1.0000 | 1.0000 |

### 4.4 Interpretabilidad: ablación de reglas y errores

La ablación *leave-one-rule-out* (Figura 3) cuantifica la contribución de cada regla. Las reglas *críticas* alcanzan caídas de $\Delta$F1 entre 0.063 y 0.101 (máximos: sistema A 0.1013 en la regla R60 de *rice*; sistema B 0.0635 en R15 de *chickpea*; sistema C 0.0632 en R74 de *lentil*), mientras que las reglas *marginales/redundantes* presentan deltas pequeños, no necesariamente cero.

**Figura 3.** Importancia de reglas mediante ablación *leave-one-rule-out* (referencia `seed=10`; un fold por sistema). Unas pocas reglas críticas concentran la contribución al Macro F1.
![Figura 3: Ablación de reglas](figures/fig05_rule_ablation_importance.pdf)

La matriz de confusión 22×22 del GA+ANFIS B muestra que los errores residuales ocurren principalmente entre cultivos con necesidades edafoclimáticas similares (legumbres, cucurbitáceas), no al azar; los pares más confundidos son maíz–algodón y arroz–yute. Esto indica que las fronteras aprendidas son agronómicamente coherentes.

---

## 5. Discusión

La validación cruzada de cinco divisiones permitió obtener resultados más estables que una única partición de datos. Aunque el sistema híbrido integra redes neuronales, lógica difusa y algoritmos genéticos de forma funcional, la ANN continúa funcionando como una caja negra cuya interpretación depende de técnicas externas como SHAP [@lundberg2017shap], mientras que el sistema difuso ofrece reglas legibles directamente auditables en el campo.

### 5.1 Interpretabilidad frente a precisión bruta

Random Forest alcanza un Macro F1 de 0.9977 en la partición fija del Avance 2, valor no comparable con la evaluación K-Fold. En esta última los mayores Macro F1 medios corresponden al Árbol de Decisión y a GA+ANN, seguidos por los neuro-difusos: el ANFIS sin GA C obtiene el mejor F1 medio de su familia (154 reglas), GA+ANFIS A es el mejor entre los optimizados (28.8 reglas) y GA+ANFIS B representa un compromiso intermedio (44.2 reglas).

El proyecto prioriza la interpretabilidad sobre la precisión bruta: un modelo de Random Forest es una caja negra que no puede explicar por qué recomienda arroz y no maíz, mientras que el ANFIS conserva reglas legibles del tipo "SI el nitrógeno es alto Y la humedad es alta ENTONCES arroz". Para un agricultor que necesita entender la razón detrás de cada recomendación, un modelo que acierte el 96 % y explique su decisión es preferible a uno que acierte el 99 % sin ofrecer justificación técnica.

### 5.2 Sobreajuste en el Sistema C frente al Sistema B

El Sistema C (154 reglas) es más complejo que el Sistema B (110 reglas). En la entrega final el ANFIS sin GA C obtuvo un Macro F1 de $0.9703 \pm 0.0035$, superior al $0.9638 \pm 0.0106$ del Sistema B; sin embargo, GA+ANFIS C cae a $0.9506 \pm 0.0139$, inferior al de los sistemas A y B optimizados. Una explicación plausible es que optimizar un cromosoma de 255 genes con 154 reglas dificulta la búsqueda evolutiva y puede favorecer el sobreajuste. Esta hipótesis no se contrasta directamente con los artefactos actuales; además, el ANFIS sin GA C obtiene el mejor F1 medio de su familia, por lo que mayor complejidad no implica siempre peor precisión.

### 5.3 Controles de integridad y ausencia de fuga de datos

Para respaldar la integridad metodológica se aplicaron controles de integridad y cordura; no todos constituyen una prueba directa contra fuga de datos:

- **Cero filas duplicadas:** no hay registros repetidos dentro de entrenamiento, validación y prueba, ni coincidencias exactas entre particiones.
- **Techo del problema (1-NN, Avance 2 con partición fija 60/20/20):** un modelo trivial de vecino más cercano acierta 0.9864 en prueba en esa fase; este valor proviene de análisis previos y no de los artefactos K-Fold, por lo que no constituye una cota bajo K-Fold.
- **Errores con sentido agronómico:** los errores ocurren principalmente entre cultivos con necesidades similares (legumbres, cucurbitáceas), no al azar.
- **Equivalencia en frío (Avance 2, partición fija):** el ANFIS sin entrenar replica al FIS puro con una diferencia máxima de puntajes de 0.0000003; es una verificación de implementación de esa fase y no evidencia K-Fold.

Estos controles respaldan la reproducibilidad y la cordura del sistema. El argumento principal contra la fuga de datos es el diseño de validación cruzada K-Fold estratificada, con escaladores ajustados solo en entrenamiento y prueba aislada por fold.

### 5.4 Cumplimiento de la hipótesis

La hipótesis del proyecto planteaba reducir al menos el 40 % de las reglas activas perdiendo menos del 2 % en Macro F1. En el modo `standard` (una semilla, cinco folds), GA+ANFIS Sistema B cumple en media el criterio numérico: reduce el 59.82 % de las reglas activas (110 → 44.2) y el 59.6 % de los parámetros entrenables (19 430 → 7 849), con una pérdida media de $-0.14$ puntos porcentuales en Accuracy ($0.9641 \rightarrow 0.9627$) y $-0.13$ puntos porcentuales en Macro F1 ($0.9638 \rightarrow 0.9625$); el resumen K-Fold reporta cero clases sin cobertura. Este cumplimiento es descriptivo: con cinco bloques, los contrastes Wilcoxon pareados no alcanzan el nivel 0.05 ($p \geq 0.0625$). En el Sistema A, la optimización mejora el Accuracy en $+4.73$ puntos porcentuales ($0.9186 \rightarrow 0.9659$) y el Macro F1 en $+4.85$ puntos porcentuales ($0.9170 \rightarrow 0.9655$) usando solo 28.8 reglas, menos que las 34 hojas del Árbol de Decisión.

### 5.5 Interpretabilidad local: reglas y casos auditados

El sistema difuso permite extraer reglas en lenguaje natural validables por un agrónomo; por ejemplo, la regla **R#100** para arroz: "SI nitrógeno es alto Y humedad es alta Y precipitación es muy alta ENTONCES arroz". Dos casos auditados lo ilustran: el #375 (*coconut*) se resuelve con confianza del 99.9 %, y el #72 (*kidneybeans*) diferencia frijol de garbanzo pese a perfiles similares, gracias al peso diferencial de las reglas activadas. El sistema no solo predice, sino que explica por qué se toma cada decisión.

---

## 6. Conclusiones y Trabajo Futuro

Se cumplió el objetivo de integrar los tres pilares de la computación flexible —redes neuronales artificiales, sistemas difusos y algoritmos genéticos— en un sistema híbrido funcional que recomienda cultivos de forma interpretable, comparando quince configuraciones de modelos bajo validación cruzada K-Fold de cinco divisiones con aislamiento del conjunto de prueba.

Entre los hallazgos principales destaca que el sistema neuro-difuso ANFIS mejora al sistema difuso puro sin agregar reglas nuevas, solo ajustando sus campanas con los datos, y que el algoritmo genético logra reducir la complejidad del modelo sin perder apenas calidad predictiva: GA+ANFIS (Sistema B) reduce el 59.82 % de las reglas activas con una pérdida media de $-0.13$ puntos porcentuales en Macro F1. También se confirmó que las redes neuronales artificiales aciertan pero no explican sus decisiones, mientras que los sistemas difusos entregan reglas directamente legibles para un agrónomo. El frente de Pareto y las pruebas estadísticas evidencian un compromiso cuantificable entre precisión, interpretabilidad y complejidad estructural.

### 6.1 Limitaciones

Aunque se aplicó validación cruzada de cinco divisiones, la red neuronal artificial sigue siendo una caja negra cuya interpretación depende de técnicas externas como SHAP. El sistema depende de datos bien medidos y representativos, y los resultados corresponden al dataset original de 2 200 parcelas, sin probarse aún en nuevas regiones o temporadas. Además, con una sola semilla experimental (modo `standard`) los contrastes Wilcoxon no alcanzan significancia; la corrida `full` con cinco semillas aumentará la potencia estadística.

### 6.2 Trabajo futuro

Se propone explorar otras metaheurísticas además del algoritmo genético, incorporar datos de otras parcelas o regiones para ampliar los cultivos y condiciones representadas, probar técnicas de explicabilidad distintas a SHAP para los modelos de línea de base y validar el sistema frente a temporadas o localidades nuevas.

---

## Agradecimientos y declaración de intereses

**Agradecimientos.** Los autores agradecen a la Universidad Tecnológica de la Mixteca el soporte logístico para el desarrollo de este proyecto. `<PENDIENTE: número de proyecto o beca, si aplica>`.

**Divulgación de intereses.** Los autores declaramos no tener conflictos de intereses relacionados con el contenido de este artículo.

---

## Referencias

> Las claves `[@...]` corresponden a `referencias.bib`. Estilo de salida: Springer `splncs04`.

1. [@fuzzy_crop_2020] Banerjee, G., Sarkar, U., Ghosh, I.: A fuzzy logic-based crop recommendation system. In: Proc. Int. Conf. on Frontiers in Computing and Systems (COMSYS 2020), AISC vol. 1255, pp. 57–69. Springer, Singapore (2021).
2. [@fernandez2019xai] Fernandez, A., Herrera, F., Cordon, O., del Jesus, M.J., Marcelloni, F.: Evolutionary fuzzy systems for explainable artificial intelligence. IEEE Comput. Intell. Mag. 14(1), 69–81 (2019).
3. [@gad2024pygad] Gad, A.F.: PyGAD: an intuitive genetic algorithm Python library. Multimedia Tools and Applications 83, 58029–58042 (2024).
4. [@cropdataset] Indian Institute of Food, Agriculture and Forestry / ICAR, Kaggle: Crop recommendation dataset. Repositorio en línea (2020). 2 200 registros, 7 variables, 22 clases.
5. [@jang1993anfis] Jang, J.S.: ANFIS: adaptive-network-based fuzzy inference system. IEEE Trans. Syst. Man Cybern. 23(3), 665–685 (1993).
6. [@anfis_svm_po] Jithendra, T., Divya, A., Aljubayri, I., Haritha, T., Khan, M.Z.: Two-stage rainfall forecasting and crop classification using puma-optimized ANFIS–SVM. Smart Agricultural Technology 13, 101719 (2026).
7. [@lundberg2017shap] Lundberg, S.M., Lee, S.I.: A unified approach to interpreting model predictions. In: Advances in Neural Information Processing Systems (NeurIPS), vol. 30 (2017).
8. [@takagi1985fuzzy] Takagi, T., Sugeno, M.: Fuzzy identification of systems and its applications to modeling and control. IEEE Trans. Syst. Man Cybern. SMC-15(1), 116–132 (1985).
9. [@zadeh1965fuzzy] Zadeh, L.A.: Fuzzy sets. Information and Control 8(3), 338–353 (1965).
