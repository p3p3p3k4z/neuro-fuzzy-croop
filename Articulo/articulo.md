# Introducción {#sec:introduccion}

Elegir el cultivo adecuado para una parcela exige combinar información
de suelo y clima. Aunque el aprendizaje automático alcanza gran
exactitud, la mayoría de los modelos operan como cajas negras que no
justifican sus decisiones. Para un agrónomo no basta saber *qué* cultivo
se recomienda; necesita entender *por qué* y bajo qué rangos físicos,
algo indispensable para confiar en la herramienta en campo: en la
práctica, un modelo que acierte cerca de $97.6$ % y explique su decisión
en lenguaje físico suele ser más útil que una caja negra con $99$ %.

La *computación flexible* une precisión y legibilidad al combinar redes
neuronales artificiales (ANN), sistemas difusos con reglas
*SI--ENTONCES* [@takagi1985fuzzy] y algoritmos genéticos
(AG) [@gad2024pygad]. En esta familia destaca ANFIS
(*Adaptive-Network-based Fuzzy Inference System*), que traduce reglas
lingüísticas en una red entrenable [@jang1993anfis].

En este artículo evaluamos un sistema neuro-difuso evolutivo (ANFIS +
PyGAD) para recomendar veintidós cultivos a partir de siete variables
físicas en el *Crop Recommendation Dataset* [@cropdataset] (2 200
parcelas). Comparamos dieciséis modelos ---incluido Random Forest
(RF) [@breiman2001randomforest]--- con validación cruzada K-Fold
estratificada (cinco divisiones por cinco semillas), aislando la prueba
para evitar sesgos. Como criterio práctico de poda, buscamos reducir al
menos $40$ % de las reglas con menos de $2$ % de caída en Macro F1
respecto a ANFIS sin AG. Nuestras contribuciones son:

- Un esquema ANFIS + PyGAD con cromosoma de tres bloques y función de
  aptitud que premia precisión, pocas reglas y cobertura de todos los
  cultivos.

- Una comparativa uniforme de 16 modelos con $\kappa$ de Cohen, MCC
  (medidas que confirman el acierto más allá del azar), tamaño, tiempo
  de respuesta y memoria.

- Un análisis de explicabilidad (XAI) con ablación (apagar una regla a
  la vez), importancia por permutación (desordenar cada variable),
  reglas en unidades físicas y revisión de errores.

- Un barrido multiobjetivo de Pareto y pruebas estadísticas no
  paramétricas (Friedman y Wilcoxon con ajuste de Holm--Bonferroni).

El resto del trabajo se organiza así: la
Sección [2](#sec:relacionado){reference-type="ref"
reference="sec:relacionado"} revisa antecedentes; la
Sección [3](#sec:metodologia){reference-type="ref"
reference="sec:metodologia"} explica datos y método; la
Sección [4](#sec:resultados){reference-type="ref"
reference="sec:resultados"} presenta resultados; la
Sección [5](#sec:discusion){reference-type="ref"
reference="sec:discusion"} discute hallazgos y límites; y la
Sección [6](#sec:conclusiones){reference-type="ref"
reference="sec:conclusiones"} resume las conclusiones.

# Trabajos Relacionados {#sec:relacionado}

En el *Crop Recommendation Dataset* [@cropdataset] abundan estudios con
clasificadores clásicos ---árboles, SVM, redes neuronales y ensambles
como Random Forest [@breiman2001randomforest]--- que reportan
exactitudes superiores al 99 % en una sola división 80/20. Sin embargo,
evaluar en una única partición oculta la variabilidad entre muestras y
no entrega reglas que un agrónomo pueda revisar. Para comparar
clasificadores de forma robusta sobre múltiples conjuntos de datos,
Demšar [@demsar2006statistical] sugiere pruebas por rangos (Friedman y
post-hoc) ajustadas por comparaciones múltiples; aquí adoptamos ese
marco de forma descriptiva sobre bloques pareados de un mismo dataset.

En agricultura, la lógica difusa ofrece explicabilidad directa desde el
diseño (*ante-hoc*) mediante reglas comprensibles [@fuzzy_crop_2020],
mientras que Jang [@jang1993anfis] integró esas reglas en redes
adaptativas (ANFIS). Un ejemplo reciente es el sistema de
Mhaske [@mhaske2025fuzzy], que emplea cinco variables de suelo (N, P, K,
pH y carbono orgánico), funciones triangulares y una salida porcentual
de aptitud, pero omite variables climáticas y optimización evolutiva; en
contraste, nuestro esquema evoluciona un sistema neuro-difuso sobre
siete variables edafoclimáticas y veintidós cultivos.

Otros trabajos combinan ANFIS con metaheurísticas, como ANFIS--SVM
optimizado con el algoritmo Puma [@anfis_svm_po], aunque rara vez
reportan el balance entre número de reglas, parámetros y legibilidad.
Por su parte, Setnes et al. [@setnes1998similarity] estudiaron cómo
simplificar reglas sin perder significado lingüístico, e Ishibuchi y
Nojima [@ishibuchi2009multiobjective] sentaron las bases de la
optimización genética multiobjetivo para sistemas difusos. En esa línea,
los sistemas difusos evolutivos [@fernandez2019xai] ---implementables
con PyGAD [@gad2024pygad]--- ajustan estructura y parámetros a la vez.
Aquí integramos reglas auditables y análisis posterior bajo un protocolo
K-Fold estricto, un frente de Pareto y pruebas estadísticas con
corrección de Holm.

# Metodología {#sec:metodologia}

## Datos, particiones y semillas

El *Crop Recommendation Dataset* [@cropdataset] reúne 2 200 parcelas
balanceadas (22 cultivos, 100 muestras por clase), sin valores nulos ni
duplicados. Cada parcela describe siete variables físicas con rangos o
universos $U$ fijos (Cuadro [1](#tab:universos){reference-type="ref"
reference="tab:universos"}).

::: {#tab:universos}
  Variable        Unidad           $U$       Variable        Unidad         $U$
  --------------- ----------- -------------- --------------- -------- ----------------
  Nitrógeno (N)   kg/ha         $[0,140]$    Humedad         \%        $[14.0,100.0]$
  Fósforo (P)     kg/ha         $[5,145]$    pH              pH         $[3.5,10.0]$
  Potasio (K)     kg/ha         $[5,205]$    Precipitación   mm        $[20.0,300.0]$
  Temperatura     $^\circ$C    $[8.0,45.0]$                           

  : Universos de discurso $U$ de las siete variables edafoclimáticas
  (extremos físicos redondeados que contienen los mínimos y máximos
  reales del dataset: Temp. $[8.83,43.68]\,^\circ$C,
  Hum. $[14.26,99.98]$ %, pH $[3.50,9.94]$ y
  Precip. $[20.21,298.56]$ mm).
:::

Aplicamos validación cruzada K-Fold estratificada (5 divisiones, semilla
42; folds numerados $1,\ldots,5$). En términos simples, los datos se
reparten en cinco partes iguales manteniendo la proporción de cada
cultivo: en cada vuelta, 20 % queda guardado para prueba (440 parcelas)
y el 80 % restante se divide en entrenamiento (1 320) y validación
(440), logrando un reparto global 60/20/20. Los escaladores y reglas
iniciales se ajustan solo en entrenamiento; el conjunto de prueba se
evalúa una sola vez al final. Al repetir el proceso con cinco semillas
aleatorias ($\{10,20,30,40,50\}$), obtenemos 25 bloques de evaluación
(fold$\times$semilla) por modelo.

## Modelos comparados y arquitectura difusa

Evaluamos dieciséis configuraciones agrupadas en cuatro familias:
(1) **Árboles:** Árbol de Decisión (DT, hasta 34 hojas) y Random Forest
(RF, ensamble de 300 árboles) [@breiman2001randomforest]. (2) **Redes
neuronales:** MLP base (capas 7--64--32--22, activación ReLU, dropout
0.2, Adam) y GA+ANN, donde PyGAD [@gad2024pygad] ajusta profundidad,
neuronas, activación y tasa de aprendizaje. (3) **Sistemas difusos puros
(FIS, TSK orden 0):** usan salidas constantes fijas con $K\in\{3,5,7\}$
campanas gaussianas por variable (sistemas A, B y C;
$R=22K\in\{66,110,154\}$ reglas). Las campanas se reparten de forma
uniforme sobre $U$ con ancho $\sigma_j=(U_{\max,j}-U_{\min,j})/(2K)$.
Después, K-Means por cultivo (`n_clusters`$\,=\,K$, `n_init`$\,=\,10$)
agrupa los datos y asigna cada regla a la etiqueta más cercana: así las
reglas no se escriben a mano, sino que nacen de la huella edafoclimática
real de cada cultivo. (4) **ANFIS sin GA (TSK orden 1) y variantes
evolutivas:** ANFIS usa salidas lineales ajustables entrenadas con Adam
(30 épocas, `lr`$=0.01$, lote 32, *weight decay*
$10^{-4}$) [@jang1993anfis]. Sobre esa base, GA+FIS y GA+ANFIS
evolucionan la geometría de las campanas y qué reglas permanecen
encendidas: GA+FIS mantiene salidas fijas (poda física), mientras
GA+ANFIS reentrena las salidas lineales 30 épocas manteniendo las
campanas congeladas (poda por enmascaramiento).

Implementado en PyTorch, el modelo ANFIS ejecuta cinco capas:
(1) membresía gaussiana
$\mu_{ij}(x_j)=\exp\!\big({-}(x_j-c_{ij})^2/(2\sigma_{ij}^2)\big)$;
(2) activación logarítmica de cada regla activa ($m_r=1$),
$\log w_r=\sum_j\log\mu_{a_{rj},j}(x_j)$; (3) normalización
numéricamente estable (*log-sum-exp*),
$\overline{w}_r=\exp(\log w_r)/\sum_{k:\,m_k=1}\exp(\log w_k)$;
(4) salida por regla $f_{r,c}(x)=b_{r,c}+\sum_j a_{r,c,j}\tilde x_j$ en
orden 1 (o constante en orden 0), donde la entrada normalizada respecto
al universo fijo es
$\tilde x_j=(x_j-U_{\min,j})/(U_{\max,j}-U_{\min,j})\in[0,1]$; y
(5) *softmax* sobre la agregación ponderada
$z_c=\sum_r \overline{w}_r f_{r,c}$ (al ser tipo Sugeno, no existe etapa
de desfuzificación). El número de parámetros estructurales
(Cuadro [2](#tab:M1){reference-type="ref" reference="tab:M1"}) sigue la
regla: $$\label{eq:param-count}
N_{\mathrm{par}} =
\begin{cases}
14K + 22R_{act}, & \text{FIS / GA+FIS (orden 0)},\\
14K + 22\cdot 8\cdot R_{act}, & \text{ANFIS / GA+ANFIS (orden 1)},
\end{cases}$$ que suma las $14K$ premisas (centro y ancho por variable)
más los consecuentes de las reglas activas ($22\times8=176$ por regla en
orden 1). Sin poda resultan 1 494/2 490/3 486 parámetros en FIS y
11 658/19 430/27 202 en ANFIS (A/B/C); con poda, GA+ANFIS B ronda 6 892.

## Optimización genética y reproducibilidad

Cada solución (cromosoma) de GA+ANFIS codifica $3+14K+R$ genes
(111/183/255 en A/B/C): tres hiperparámetros
($\log_{10}\mathrm{lr}\in[-4,-2]$, lote en $\{16,32,64,128\}$ y
$\log_{10}$ *weight decay* en $[-6,-2]$), los centros y anchos
$(c_{ij},\sigma_{ij})$, y una máscara binaria que enciende o apaga cada
regla. GA+FIS omite los tres hiperparámetros ($14K+R$: 108/180/252
genes). GA+ANN usa 8 genes: número de capas (1--3), unidades de las 3
capas posibles ($\{32,64,128,256\}$, $\{16,32,64,128\}$ y
$\{16,32,64\}$), activación (ReLU, LeakyReLU o GELU), *batch norm*
$\{0,1\}$, dropout $[0,0.4]$ y $\log_{10}\mathrm{lr}\in[-4,-2]$. La
función de aptitud en validación combina precisión, simplicidad y
cobertura: $$\label{eq:fitness}
\begin{aligned}
\mathrm{fitness} ={}& w_1\,\mathrm{F1}_{val}
+ w_2\!\left(1-\tfrac{R_{act}}{R_{tot}}\right)
+ w_3\!\left(1-\tfrac{TP_{act}}{TP_{tot}}\right)\\
&- \lambda_{cov} N_{uncovered} - 100\,P_{inval},
\end{aligned}$$ con $(w_1,w_2,w_3)=(0.75,0.15,0.10)$,
$\lambda_{cov}=5.0$, $TP_{act}$
según [\[eq:param-count\]](#eq:param-count){reference-type="eqref"
reference="eq:param-count"}, $N_{uncovered}$ el número de cultivos sin
regla activa y $P_{inval}$ las violaciones de validez (genes no finitos,
centros desordenados o máscara vacía). Los dos términos de compacidad
son casi colineales, por lo que actúan como un único incentivo a podar.
Una reparación automática mantiene los centros ordenados en $U$, los
anchos entre $0.02|U|$ y $0.50|U|$, y al menos una regla por cultivo.

#### Detalles de reproducibilidad.

El algoritmo genético (PyGAD) emplea torneo ($K=3$), elitismo de un
individuo, cruce uniforme y mutación adaptativa por reemplazo (tasa 25 %
$\rightarrow$ 5 %). Todas las corridas `full` usan población 30 y 50
generaciones: 10 épocas en evaluación genética y 30 en reentrenamiento
final para GA+ANN; 6 y 30, respectivamente, para GA+ANFIS y el barrido
Pareto; GA+FIS no usa épocas. El barrido Pareto prueba cuatro
combinaciones de pesos en semilla 10 y fold 1; la ablación usa A: 50/4,
B: 30/4 y C: 40/5 (folds 1-indexados). Las medias y desviaciones
estándar (DE poblacional, `ddof`$=0$) son uniformes en los 16 modelos.
Además de Accuracy y Macro F1, reportamos $\kappa$ de Cohen y MCC
(concordancia más allá del azar), latencia (ms/muestra), memoria (MB) y
parsimonia ($100\,\mathrm{F1}/N_{\mathrm{par}}$ y
$\mathrm{F1}/R_{act}$). Las pruebas de Friedman y Wilcoxon con ajuste de
Holm siguen el enfoque no paramétrico de [@demsar2006statistical]. En
Python 3.12 (scikit-learn, PyTorch y PyGAD en CPU), las 389 corridas
principales (375 K-Fold, 12 Pareto y 2 ablaciones) consumieron $67.1$ h
de CPU ($50.2$ h GA+ANFIS K-Fold y $6.4$ h Pareto \[$=56.6$ h,
$\approx84$ %\], $9.8$ h GA+ANN, $0.6$ h GA+FIS y $0.1$ h modelos sin
AG; RF suplementario: $21.2$ s, $<0.01$ h).

# Resultados {#sec:resultados}

El Cuadro [2](#tab:M1){reference-type="ref" reference="tab:M1"}
concentra las métricas completas de los dieciséis modelos en prueba (25
bloques fold$\times$semilla). Random Forest encabeza la precisión bruta
(Macro F1 $0.9938\pm0.0022$), seguido del Árbol de Decisión
($0.9829\pm0.0042$). Entre los modelos basados en reglas difusas,
GA+ANFIS obtiene resultados muy competitivos (C: $0.9778$, B: $0.9761$,
A: $0.9740$). Las métricas complementarias $\kappa$ y MCC siguen
fielmente al Macro F1 en todos los casos. La
Figura [1](#fig:boxplot){reference-type="ref" reference="fig:boxplot"}
visualiza la dispersión de los 25 bloques y el cambio que introduce el
algoritmo genético frente a cada modelo base.

![Macro F1 en prueba por modelo en los 25 bloques (panel **a**, 16
modelos incluido RF) y diferencia pareada $\mathrm{GA}-\mathrm{base}$
(panel **b**, valor $p$ crudo de
Wilcoxon).](iris_fig01_kfold_macro_f1.pdf){#fig:boxplot width="74%"}

::: {#tab:M1}
  Modelo           Acc.   Macro F1    $\kappa$/MCC   Reglas    Paráms.   Inf. (ms)   Mem. (MB)         Parsim.
  ------------ -------- ---------- --------------- -------- ---------- ----------- ----------- ---------------
  MLP Base       0.9480     0.9474   0.9455/0.9458      ---       3318      0.0007      0.0152      0.0286/---
  DT             0.9829     0.9829   0.9821/0.9821      ---   34 hojas      0.0005      0.0979             ---
  RF             0.9938     0.9938   0.9935/0.9935      ---        ---      0.2205     10.4023             ---
  GA+ANN         0.9760     0.9757   0.9749/0.9750      ---       2216      0.0009      0.0115      0.0440/---
  FIS A          0.6966     0.6616   0.6822/0.6898     66.0       1494      0.0061      1.2249   0.0443/0.0100
  ANFIS A        0.9094     0.9081   0.9050/0.9060     66.0      11658      0.0034      0.0506   0.0078/0.0138
  GA+FIS A       0.6702     0.6305   0.6545/0.6616     33.8        786      0.0032      0.6819   0.0802/0.0186
  GA+ANFIS A     0.9743     0.9740   0.9730/0.9732     26.4       4688      0.0022      0.0506   0.0208/0.0369
  FIS B          0.9297     0.9286   0.9264/0.9270    110.0       2490      0.0113      2.0168   0.0373/0.0084
  ANFIS B        0.9678     0.9674   0.9663/0.9665    110.0      19430      0.0057      0.0831   0.0050/0.0088
  GA+FIS B       0.8604     0.8551   0.8537/0.8555     53.1       1238      0.0052      1.0532   0.0691/0.0161
  GA+ANFIS B     0.9762     0.9761   0.9750/0.9752     38.8       6892      0.0028      0.0831   0.0142/0.0252
  FIS C          0.9504     0.9500   0.9480/0.9483    154.0       3486      0.0149      2.8088   0.0273/0.0062
  ANFIS C        0.9662     0.9659   0.9646/0.9648    154.0      27202      0.0079      0.1156   0.0036/0.0063
  GA+FIS C       0.8693     0.8648   0.8630/0.8645     68.3       1600      0.0068      1.3577   0.0540/0.0127
  GA+ANFIS C     0.9778     0.9778   0.9768/0.9769     54.5       9694      0.0034      0.1156   0.0101/0.0179

  : Comparativa maestra de los 16 modelos en K-Fold (conjunto de prueba;
  $n=25$ bloques fold$\times$semilla por modelo): rendimiento,
  complejidad, coste de inferencia y parsimonia.
:::

::: minipage
*Notas:* K-Fold estratificado 5$\times$`<!-- -->`{=html}5 semillas
$\{10,20,30,40,50\}$, $n=25$ bloques/modelo (corrida `full`: 389 runs).
Acc./Macro F1: medias de 25 bloques; desviaciones estándar disponibles
en material suplementario (`ddof`$=0$). $\kappa$/MCC: medias exactas de
25 runs (sin faltantes). Reglas act.: media $m_r=1$ tras reparación.
Paráms.: media
Ec. ([\[eq:param-count\]](#eq:param-count){reference-type="ref"
reference="eq:param-count"}); incluye premisas/consecuentes activos (en
ANFIS/GA+ANFIS premisas congeladas por AG). DT: 34 hojas
(ref. estructural). RF: `---` (ensamble de 300 árboles;
$\approx 20\,823$ hojas y $\approx 41\,347$ nodos por corrida).
Inf./Mem.: medias en prueba. Parsim.:
$100\,\mathrm{MacroF1}/N_{\mathrm{par}}$ / $\mathrm{MacroF1}/R_{act}$;
`---` si no aplica.
:::

## Precisión, poda, eficiencia y efecto negativo en GA+FIS

Al evolucionar ANFIS (salidas ajustables), el AG reduce las reglas
activas de $66\rightarrow26.4$ ($-60.0$ %), $110\rightarrow38.8$
($-64.8$ %) y $154\rightarrow54.5$ ($-64.6$ %) en A/B/C, y mejora al
mismo tiempo el acierto frente a su versión sin AG. En velocidad y
memoria, GA+ANFIS resulta casi cien veces más rápido y mucho más ligero
que Random Forest (cientos de veces menos RAM), aunque el Árbol de
Decisión sigue siendo el modelo más liviano del conjunto (cifras exactas
en Cuadro [2](#tab:M1){reference-type="ref" reference="tab:M1"}).

Por el contrario, cuando el AG poda un sistema difuso puro (FIS, salidas
fijas), el Macro F1 cae de forma marcada en los tres tamaños (A, B y C).
Esto muestra que la optimización genética solo beneficia cuando las
salidas pueden reajustarse tras eliminar reglas redundantes.

## Pruebas estadísticas por rangos

La prueba de Friedman detecta diferencias globales significativas tanto
en los siete modelos representativos ($\chi^2=138.051$,
$p=2.58\times10^{-27}$) como en los dieciséis completos
($\chi^2=351.708$, $p=9.23\times10^{-66}$). De los once contrastes
pareados de Wilcoxon (25 bloques, precisión completa) ajustados por
Holm--Bonferroni, diez son significativos (ningún valor $p$ es cero
literal):

- **Modelos de referencia:** RF supera a DT
  ($p_{\mathrm{raw}}=3.27\times10^{-5}$,
  $p_{\mathrm{Holm}}=1.92\times10^{-4}$) y a GA+ANFIS C
  ($p_{\mathrm{raw}}=5.96\times10^{-8}$,
  $p_{\mathrm{Holm}}=6.56\times10^{-7}$); DT supera a GA+ANFIS C
  ($p_{\mathrm{raw}}=2.26\times10^{-3}$,
  $p_{\mathrm{Holm}}=4.51\times10^{-3}$).

- **Efecto del AG en redes y ANFIS:** GA+ANN supera a MLP Base
  ($p_{\mathrm{raw}}=1.79\times10^{-7}$,
  $p_{\mathrm{Holm}}=1.25\times10^{-6}$). GA+ANFIS mejora a ANFIS sin GA
  en A ($p_{\mathrm{raw}}=5.96\times10^{-8}$,
  $p_{\mathrm{Holm}}=6.56\times10^{-7}$), B
  ($p_{\mathrm{raw}}=1.62\times10^{-4}$,
  $p_{\mathrm{Holm}}=6.49\times10^{-4}$) y C
  ($p_{\mathrm{raw}}=3.19\times10^{-5}$,
  $p_{\mathrm{Holm}}=1.92\times10^{-4}$).

- **Efecto negativo en FIS puro:** GA+FIS empeora frente a FIS puro en A
  ($p_{\mathrm{raw}}=3.29\times10^{-4}$,
  $p_{\mathrm{Holm}}=9.87\times10^{-4}$), B y C (ambos
  $p_{\mathrm{raw}}=5.96\times10^{-8}$,
  $p_{\mathrm{Holm}}=6.56\times10^{-7}$).

- **Tamaño B frente a C:** GA+ANFIS C no difiere de forma significativa
  respecto a B ($p_{\mathrm{raw}}=p_{\mathrm{Holm}}=0.2996$).

## Frente de Pareto, cobertura y explicabilidad

La Figura [2](#fig:pareto){reference-type="ref" reference="fig:pareto"}
muestra las doce configuraciones multiobjetivo probadas (semilla 10,
fold 1); seis resultan óptimas en Pareto al equilibrar Macro F1 en
validación, reglas activas y parámetros. Como referencia de un solo
bloque, destaca que la configuración B con pesos $(0.75,0.15,0.10)$
entra al frente por apenas $+0.0001$ en validación sobre A
$(0.90,0.05,0.05)$, aunque con menor acierto en prueba.

![Barrido multiobjetivo (12 configuraciones, semilla 10, fold 1). Los
rombos con borde negro señalan las 6 soluciones Pareto-óptimas en (F1
val., reglas activas, parámetros $TP$); junto a cada punto figuran las
reglas activas.](iris_fig02_pareto_frontera.pdf){#fig:pareto
width="85%"}

En las 150 corridas evolutivas principales nunca quedó un cultivo sin
regla activa tras la reparación automática. El caso preliminar del
Cuadro [3](#tab:coverage){reference-type="ref" reference="tab:coverage"}
ilustra por qué importa: al reactivar tres reglas (#41, #97 y #104), los
cultivos descubiertos bajan de 3 a 0 y el Macro F1 sube de $0.9545$ a
$0.9793$. Notablemente, *pomegranate* ya mantenía F1 $=1.0000$ antes de
reparar gracias a las salidas lineales compartidas de TSK-1 y la
normalización *softmax* de las demás reglas activas.

::: {#tab:coverage}
  Cultivo                    Reglas antes   Reglas después   F1 antes   F1 después
  ------------------------- -------------- ---------------- ---------- ------------
  *jute* (yute)                   0               1           0.7222      0.9756
  *pomegranate* (granada)         0               1           1.0000      1.0000
  *rice* (arroz)                  0               1           0.7556      0.9744

  : Estudio de caso de reparación de cobertura (partición fija
  preliminar, semilla 42, fuera de K-Fold).
:::

La *ablación* consiste en apagar una regla a la vez para medir cuánto
cae el acierto en validación. Como resume la
Figura [3](#fig:ablation){reference-type="ref"
reference="fig:ablation"}, unas pocas reglas sostienen la mayor parte
del rendimiento (12/15/12 reglas críticas en A/B/C), encabezadas por R#2
(*apple*) en A, R#28 (*coffee*) en B y R#68 (*kidneybeans*) en C. En la
auditoría de confusiones de GA+ANFIS B (11 000 predicciones: 262
errores), el par *rice*$\leftrightarrow$ *jute* concentra casi 40 % de
los fallos, seguido de legumbres y *maize*$\rightarrow$*cotton*.

![Ablación *leave-one-rule-out* en GA+ANFIS A/B/C (top 3/2/2 por
categoría; bloques de referencia independientes), con índice
$t=(R\bmod K)+1$ y
$(R\#)$.](iris_fig05_ablacion_reglas.pdf){#fig:ablation width="78%"}

La *importancia por permutación* desordena los valores de una variable a
la vez y mide cuánto empeora el Macro F1: cuanto mayor es la caída, más
depende el modelo de esa entrada. La
Figura [4](#fig:permutation){reference-type="ref"
reference="fig:permutation"} muestra este análisis sobre cinco modelos
del Sistema B (elegido por ser más compacto sin perder significancia
frente a C). En todas las familias dominan la humedad, la lluvia y los
nutrientes N, P y K, mientras que temperatura y pH tienen un peso mucho
menor.

![Importancia por permutación ($\Delta$ Macro F1, 25 bloques) en cinco
modelos del Sistema B. Humedad, lluvia y NPK dominan en todas las
familias
evaluadas.](iris_fig08_permutation_importance.pdf){#fig:permutation
width="80%"}

# Discusión {#sec:discusion}

## Precisión bruta frente a explicabilidad

En precisión bruta lideran RF y el Árbol de Decisión; GA+ANFIS queda
apenas medio punto por debajo del árbol y $1.6$ puntos por debajo de RF.
Sin embargo, RF y GA+ANN operan como cajas negras, y el árbol usa 34
cortes rígidos que no modelan transiciones suaves ante pequeñas
variaciones de suelo o clima. El valor de GA+ANFIS reside en combinar
reglas "SI ...ENTONCES ..." competitivas con una mejora clara sobre su
versión sin AG y un coste mucho menor que RF en tiempo de respuesta y
memoria.

Los experimentos muestran dos comportamientos opuestos del algoritmo
genético: en ANFIS (salidas ajustables) cumple con holgura el criterio
operativo de podar al menos $40$ % de reglas con menos de $2$ % de
pérdida; en FIS puro (salidas fijas), podar degrada el desempeño.
Además, al no haber diferencia estadística concluyente entre los
sistemas B y C (y dado que, sin AG, ANFIS C rinde un poco menos que B),
el Sistema B ofrece la opción por defecto más equilibrada y sencilla.

## Reglas reales, estabilidad e integridad

Los errores de GA+ANFIS B tienen sentido agronómico y no son ruido al
azar: se concentran entre cultivos con condiciones parecidas (sobre todo
arroz y yute, y algunas legumbres). Para medir si el algoritmo elige
siempre las mismas reglas, calculamos el *índice de Jaccard* ---qué
tanto coinciden dos conjuntos de reglas entre corridas---. Los valores
medios resultan bajos (GA+ANFIS: $0.216$--$0.250$; GA+FIS:
$0.288$--$0.353$), lo que indica que existen varias combinaciones de
reglas distintas capaces de resolver el mismo problema cuando las
variables están correlacionadas.

Como prueba de integridad preliminar (*equivalencia en frío*), un ANFIS
sin entrenar igualó las salidas del FIS puro con diferencia máxima
$\le 3\times10^{-7}$. Como muestra directa de explicabilidad *ante-hoc*,
transcribimos dos reglas del bloque de referencia GA+ANFIS B (semilla
30, fold 4; etiquetas base $k=1,\ldots,5$):

> **R#28 (*coffee*, $\Delta\mathrm{F1}=0.1071$, crítica):** SI N es Alto
> ($k{=}4$: $103.0\pm68.3$ kg/ha) Y P es Bajo ($k{=}2$:
> $44.2\pm17.8$ kg/ha) Y K es Bajo ($k{=}2$: $66.3\pm47.1$ kg/ha) Y
> Temp. es Medio ($k{=}3$: $29.8\pm16.6\,^\circ$C) Y Humedad es Medio
> ($k{=}3$: $59.8\pm15.3$ %) Y pH es Medio ($k{=}3$: $7.9\pm1.4$) Y
> Lluvia es Medio ($k{=}3$: $192.8\pm97.1$ mm) ENTONCES *coffee*.\
> **R#100 (*rice*, $\Delta\mathrm{F1}=0.0047$, moderada):** SI N es
> Medio ($k{=}3$: $46.2\pm56.9$ kg/ha) Y P es Bajo ($44.2\pm17.8$ kg/ha)
> Y K es Bajo ($66.3\pm47.1$ kg/ha) Y Temp. es Medio
> ($29.8\pm16.6\,^\circ$C) Y Humedad es Alto ($k{=}4$: $77.3\pm10.7$ %)
> Y pH es Bajo ($k{=}2$: $6.5\pm2.2$) Y Lluvia es Medio
> ($192.8\pm97.1$ mm) ENTONCES *rice*.

Estos intervalos $c\pm\sigma$ provienen de campanas gaussianas
compartidas entre los veintidós cultivos y no están recortadas al
dominio físico. Para ajustar mejor los datos, el algoritmo genético
ensancha $\sigma$ cerca de $0.50|U|$ y desplaza algunos centros (por
ejemplo, *pH Medio* hacia $7.9$), ganando precisión a costa de perder
nitidez lingüística, un compromiso clásico en simplificación de
reglas [@setnes1998similarity].

En dos parcelas reales de *coffee* del conjunto de prueba ($n=440$) de
ese mismo bloque (semilla 30, fold 4; índices 0-based), GA+ANFIS B
acierta con alta confianza en la muestra 424 (dominan R#28 y R#26) y con
menor margen en la muestra 435 (donde R#100 de *rice* pesa ligeramente
más que R#28), mostrando que la predicción surge de combinar varias
reglas activas en competencia.

## Coste y limitaciones

El experimento completo requirió $67.1$ h de CPU ($50.2$ h GA+ANFIS
K-Fold y $6.4$ h Pareto \[$=56.6$ h, $\approx84$ %\], $9.8$ h GA+ANN,
$0.6$ h GA+FIS y $0.1$ h modelos sin AG; RF suplementario: $21.2$ s,
$<0.01$ h). Como metaheurística, el algoritmo genético no garantiza el
óptimo global. Además, trabajar con un único dataset de 2 200 parcelas
limita la generalización a otras regiones, y los 25 bloques K-Fold
comparten datos entre sí, por lo que las pruebas estadísticas deben
leerse como descriptivas. El protocolo completo, semillas e
hiperparámetros figuran en la
Sección [3](#sec:metodologia){reference-type="ref"
reference="sec:metodologia"}; en esta versión doble ciego se omiten
enlaces e identidades.

# Conclusiones y Trabajo Futuro {#sec:conclusiones}

Comparamos un sistema neuro-difuso evolutivo (ANFIS + PyGAD) con quince
alternativas ---incluidos Random Forest y Árbol de Decisión--- sobre el
*Crop Recommendation Dataset* bajo validación cruzada K-Fold estricta y
métricas complementarias ($\kappa$ y MCC). Aunque Random Forest y el
árbol lideran en exactitud bruta, GA+ANFIS logra un desempeño cercano,
supera de forma significativa a su versión sin AG y elimina entre $60$ %
y $65$ % de las reglas activas. En cambio, podar un sistema difuso de
salidas fijas (FIS puro) empeora el resultado, lo que delimita con
claridad cuándo conviene emplear optimización genética.

La ablación, la importancia por permutación (humedad, lluvia y NPK como
variables clave) y la auditoría de errores confirman que la
interpretabilidad puede medirse, pero también revelan dos retos: baja
estabilidad en la selección de reglas entre corridas y alto coste de
cómputo en CPU. Como trabajo futuro proponemos validar en conjuntos de
datos externos, calibrar la confianza por muestra, restringir el
ensanchamiento de las campanas para mejorar su lectura agronómica y
acelerar la búsqueda evolutiva con parada temprana e inicialización
guiada.

::: credits
### 

Los autores declaran no tener conflictos de intereses relacionados con
el contenido de este artículo.
:::
