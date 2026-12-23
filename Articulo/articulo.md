# Introducción {#sec:introduccion}

La selección del cultivo adecuado para una parcela depende de variables
edafoclimáticas complejas. Aunque el aprendizaje automático logra alta
precisión predictiva, la mayoría de los modelos operan como cajas negras
sin justificar su decisión [@cropdataset]. Para un agrónomo no basta
conocer *qué* cultivo se sugiere, sino *por qué* y bajo qué umbrales
físicos, una opacidad que frena su adopción en campo.

La *computación flexible* equilibra precisión y explicabilidad
integrando redes neuronales artificiales (ANN), sistemas difusos con
reglas lingüísticas *SI--ENTONCES* [@zadeh1965fuzzy; @takagi1985fuzzy] y
algoritmos genéticos (AG) [@gad2024pygad]. En particular, ANFIS
(*Adaptive-Network-based Fuzzy Inference System*) combina reglas
legibles con aprendizaje híbrido [@jang1993anfis].

Este trabajo evalúa un sistema neuro-difuso evolutivo (ANFIS + PyGAD)
para recomendar veintidós cultivos a partir de siete variables físicas
en el *Crop Recommendation Dataset* [@cropdataset] (2 200 parcelas). Se
comparan dieciséis modelos ---incluido Random Forest
(RF) [@breiman2001randomforest]--- bajo validación cruzada K-Fold
estratificada ($5$ folds $\times$ $5$ semillas; $n=25$ bloques),
aislando el conjunto de prueba y tomando como criterio operativo de poda
alcanzar $\ge 40$ % de reducción de reglas con $<2$ % de caída en Macro
F1 frente a ANFIS sin GA. Las contribuciones principales son:

- Un esquema ANFIS + PyGAD con cromosoma de tres bloques y aptitud
  multiobjetivo penalizada por cobertura de clase.

- Una comparativa de 16 modelos con $\kappa$ de Cohen, MCC, parsimonia,
  latencia y memoria bajo un protocolo sin fuga de datos.

- Un análisis XAI con ablación *leave-one-rule-out*, importancia de
  permutación, reglas legibles y auditoría de confusiones.

- Un barrido de Pareto y pruebas no paramétricas (Friedman y Wilcoxon
  con corrección de Holm--Bonferroni).

La Sección [2](#sec:relacionado){reference-type="ref"
reference="sec:relacionado"} revisa trabajos previos; la
Sección [3](#sec:metodologia){reference-type="ref"
reference="sec:metodologia"} detalla datos y método; la
Sección [4](#sec:resultados){reference-type="ref"
reference="sec:resultados"} expone resultados; la
Sección [5](#sec:discusion){reference-type="ref"
reference="sec:discusion"} discute los hallazgos y limitaciones; y la
Sección [6](#sec:conclusiones){reference-type="ref"
reference="sec:conclusiones"} concluye.

# Trabajos Relacionados {#sec:relacionado}

Sobre el *Crop Recommendation Dataset* [@cropdataset] se han reportado
clasificadores convencionales (árboles, SVM, redes y ensambles como
Random Forest [@breiman2001randomforest]) con exactitudes superiores al
99 % en particiones únicas 80/20, sin controlar la variabilidad del
muestreo ni ofrecer reglas auditables. Para comparar clasificadores
sobre múltiples bloques, Demšar [@demsar2006statistical] recomienda
pruebas por rangos (Friedman y post-hoc) con corrección por
multiplicidad.

En agricultura, los sistemas difusos aportan explicabilidad *ante-hoc*
mediante reglas lingüísticas [@fuzzy_crop_2020], mientras que
Jang [@jang1993anfis] formalizó ANFIS. Enfoques recientes acoplaron
ANFIS con metaheurísticas, como ANFIS--SVM optimizado con
Puma [@anfis_svm_po], pero rara vez cuantifican el compromiso entre
número de reglas, parámetros y explicabilidad. La simplificación de
bases de reglas por similitud fue abordada por Setnes et
al. [@setnes1998similarity], y la optimización genética multiobjetivo de
sistemas difusos por Ishibuchi y Nojima [@ishibuchi2009multiobjective].

Los sistemas difusos evolutivos [@fernandez2019xai] ---implementables
con PyGAD [@gad2024pygad]--- ajustan parámetros y estructura en
conjunto. A diferencia de técnicas post-hoc como
SHAP [@lundberg2017shap], que atribuyen relevancia sin entregar reglas,
este artículo articula explicabilidad *ante-hoc* y análisis post-hoc
bajo K-Fold estricto, cuantificando el compromiso
precisión--parsimonia--complejidad mediante un frente de Pareto y
pruebas con corrección de Holm.

# Metodología {#sec:metodologia}

## Dataset, particionamiento y semillas

El *Crop Recommendation Dataset* [@cropdataset] incluye 2 200 parcelas
balanceadas (22 cultivos, 100 por clase), sin nulos ni duplicados, en
siete variables con universos $U$ fijos
(Cuadro [1](#tab:universos){reference-type="ref"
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
  empíricos del dataset: Temp. $[8.83,43.68]\,^\circ$C,
  Hum. $[14.26,99.98]$ %, pH $[3.50,9.94]$ y
  Precip. $[20.21,298.56]$ mm).
:::

Se usó validación cruzada estratificada (*5-fold*, `n_splits`$=5$,
semilla de partición 42; folds 1-indexados: $1,\ldots,5$). En cada fold,
20 % se reserva para prueba (440 parcelas) y el 80 % restante se divide
75/25 en entrenamiento (1 320) y validación (440): proporción global
60/20/20. `MinMaxScaler` y la generación de reglas K-Means se ajustan
solo en entrenamiento; prueba se evalúa una vez por bloque. Las semillas
experimentales $\{10,20,30,40,50\}$ controlan modelos, K-Means, AG y RF,
generando $n=25$ bloques fold$\times$semilla.

## Modelos evaluados y arquitectura TSK

Se comparan dieciséis configuraciones: (1) **Árboles:** Árbol de
Decisión (DT, hasta 34 hojas) y Random Forest (RF, 300
árboles) [@breiman2001randomforest]. (2) **Neuronales:** MLP base
(7--64--32--22, ReLU, dropout 0.2, 30 épocas, lote 32, optimizador
Adam [@kingma2015adam]) y GA+ANN (arquitectura de 1--3 capas, unidades,
activación, dropout, *batch norm* y tasa de aprendizaje optimizados con
PyGAD). (3) **FIS puro (TSK orden 0):** $K\in\{3,5,7\}$ gaussianas por
variable (sistemas A/B/C; $R=22K\in\{66,110,154\}$ reglas). Las
funciones de membresía iniciales se espacian uniformemente con
`np.linspace` sobre $U$ y ancho $\sigma_j=(U_{\max,j}-U_{\min,j})/(2K)$.
K-Means por clase (`n_clusters`$=K$, `n_init`$=10$) genera prototipos
asociados a la campana más cercana por variable; los consecuentes son
constantes uno-caliente. (4) **ANFIS sin GA (TSK orden 1):** toda la
base activa, entrenada con Adam (30 épocas, lr $0.01$, lote 32, *weight
decay* $10^{-4}$) [@jang1993anfis]. (5) **GA+FIS y GA+ANFIS:**
PyGAD [@gad2024pygad] evoluciona hiperparámetros, geometría gaussiana y
máscara binaria; GA+FIS conserva orden 0 (poda *física*) y GA+ANFIS
reentrena consecuentes de orden 1 por 30 épocas (poda por
*enmascaramiento*, con premisas congeladas).

En PyTorch [@paszke2019pytorch], ANFIS ejecuta cinco capas:
(1) $\mu_{ij}(x_j) = \exp\!\big({-}(x_j - c_{ij})^2 / (2\sigma_{ij}^2)\big)$;
(2) T-norma producto logarítmica,
$\log w_r = \sum_j \log \mu_{a_{rj},j}(x_j)$, sobre reglas activas
($m_r=1$); (3) normalización estable (*log-sum-exp*),
$\bar w_r = \exp(\log w_r) / \sum_{k:\,m_k=1}\exp(\log w_k)$;
(4) consecuentes $f_{r,c}(x) = b_{r,c} + \sum_j a_{r,c,j}\tilde x_j$
(orden 1) o constante (orden 0), con
$\tilde x_j = (x_j - U_{\min,j}) / (U_{\max,j} - U_{\min,j}) \in [0,1]$;
y (5) *softmax* sobre $z_c = \sum_r \bar w_r f_{r,c}$. El recuento
estructural de parámetros (Cuadro [2](#tab:M1){reference-type="ref"
reference="tab:M1"}) es: $$\label{eq:param-count}
N_{\mathrm{par}} =
\begin{cases}
14K + 22R_{act}, & \text{FIS / GA+FIS (orden 0)},\\
14K + 22\cdot 8\cdot R_{act}, & \text{ANFIS / GA+ANFIS (orden 1)},
\end{cases}$$ con $14K$ premisas y $22\times(7+1)=176$ consecuentes por
regla activa en orden 1. Sin poda resultan 1 494/2 490/3 486 (FIS A/B/C)
y 11 658/19 430/27 202 (ANFIS A/B/C); GA+ANFIS B ($R_{act}\approx38.8$)
ronda 6 892. DT reporta 34 hojas y RF no tiene recuento comparable
($\approx2.1\times
10^4$ hojas, $4.1\times 10^4$ nodos).

## Algoritmo genético, aptitud y reproducibilidad

El cromosoma de GA+ANFIS tiene $3+14K+R$ genes (111/183/255 en A/B/C):
tres hiperparámetros ($\log_{10}\mathrm{lr}\in[-4,-2]$, lote en
$\{16,32,64,128\}$, $\log_{10}$ *weight decay* en $[-6,-2]$), centros y
anchos $(c_{ij},\sigma_{ij})$, y máscara binaria. En GA+FIS se omiten
los hiperparámetros ($14K+R$: 108/180/252), y en GA+ANN hay 8 genes:
capas (1--3), unidades ($\{32,64,128,256\}$, $\{16,32,64,128\}$ y
$\{16,32,64\}$), activación (ReLU, LeakyReLU, GELU), *batch norm*
$\{0,1\}$, dropout $[0,0.4]$ y $\log_{10}\mathrm{lr}\in[-4,-2]$. La
aptitud en validación es: $$\label{eq:fitness}
\begin{aligned}
\mathrm{fitness} ={}& w_1\,\mathrm{F1}_{val}
+ w_2\!\left(1-\tfrac{R_{act}}{R_{tot}}\right)
+ w_3\!\left(1-\tfrac{TP_{act}}{TP_{tot}}\right)\\
&- \lambda_{cov} N_{uncovered} - 100\,P_{inval},
\end{aligned}$$ con $(w_1,w_2,w_3)=(0.75,0.15,0.10)$,
$\lambda_{cov}=5.0$, $TP_{act}$
según [\[eq:param-count\]](#eq:param-count){reference-type="eqref"
reference="eq:param-count"}, $N_{uncovered}\in\{0,\ldots,22\}$ clases
sin regla activa y $P_{inval}$ el conteo de violaciones (genes no
finitos, centros no monótonos o máscara vacía; GA+FIS penaliza $-100$ si
no hay reglas). Los dos términos de parsimonia son colineales salvo por
$14K$, actuando como un peso efectivo único. La reparación mantiene
centros ordenados en $U$, anchos en $[0.02,0.50]$ del universo y $\ge 1$
regla por cultivo.

Los operadores son torneo ($K=3$), elitismo (`keep_elitism`$=1$), cruce
uniforme y mutación adaptativa por reemplazo (`mutation_type=adaptive`,
tasa 25 % $\rightarrow$ 5 % según aptitud). El presupuesto `full` usa
población 30 y 50 generaciones en todos los AG: 10 épocas en evaluación
genética y 30 en reentrenamiento final para GA+ANN; 6 y 30,
respectivamente, para GA+ANFIS y el barrido Pareto; GA+FIS no usa épocas
de gradiente. Pareto evalúa cuatro pesos en `seed`$=10$/`fold`$=1$; la
ablación usa A: 50/4, B: 30/4 y C: 40/5 (folds 1-indexados:
$1,\ldots,5$). Como metaheurística, el AG no garantiza el óptimo global.

Se reportan Accuracy, Macro F1 (medias y DE poblacionales con `ddof`$=0$
uniforme en los 16 modelos sobre $n=25$ bloques),
$\kappa$ [@cohen1960coefficient], MCC [@gorodkin2004comparing], reglas,
parámetros, inferencia (ms/muestra), memoria (MB) y parsimonia
($100\,\mathrm{F1}/N_{\mathrm{par}}$ y $\mathrm{F1}/R_{act}$). Los tests
usan Friedman y Wilcoxon con corrección de
Holm [@friedman1937use; @wilcoxon1945individual; @demsar2006statistical].
La corrida `full` (Python 3.12, scikit-learn [@pedregosa2011scikit],
PyTorch, PyGAD en CPU; 389 runs: 375 principales, 12 Pareto, 2
ablaciones) acumuló 67.1 h de CPU (50.2 h GA+ANFIS K-Fold y 6.4 h Pareto
\[$=56.6$ h, $\approx84$ %\], 9.8 h GA+ANN, 0.6 h GA+FIS y 0.1 h
baselines sin GA; RF suplementario: 21.2 s, $<0.01$ h).

# Resultados {#sec:resultados}

El Cuadro [2](#tab:M1){reference-type="ref" reference="tab:M1"} compara
los dieciséis modelos en prueba ($n=25$ bloques fold$\times$semilla;
corrida `full`). Random Forest lidera en bruto (Macro F1
$0.9938\pm0.0022$), seguido del Árbol de Decisión ($0.9829\pm0.0042$).
Entre los modelos interpretables, GA+ANFIS C/B/A alcanzan
$0.9778\pm0.0077$, $0.9761\pm0.0063$ y $0.9740\pm0.0070$. Los valores de
$\kappa$ y MCC siguen estrechamente al Macro F1 en los 16 modelos, sin
datos faltantes. La Figura [1](#fig:boxplot){reference-type="ref"
reference="fig:boxplot"} muestra la distribución completa de los 25
bloques y los deltas pareados $\mathrm{GA}-\mathrm{base}$.

![Macro F1 en prueba por modelo en los 25 bloques ($n=25$; panel **a**,
16 modelos incluido RF) y deltas pareados $\mathrm{GA}-\mathrm{base}$
(panel **b**, valor $p$ crudo de
Wilcoxon).](iris_fig01_kfold_macro_f1.pdf){#fig:boxplot width="84%"}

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

## Precisión, poda, coste y resultado negativo en GA+FIS

Los FIS puros (orden 0) obtienen $0.6616/0.9286/0.9500$ (A/B/C), y ANFIS
sin GA (orden 1) sube a $0.9081/0.9674/0.9659$. Sobre esas bases,
GA+ANFIS reduce las reglas activas de $66\rightarrow26.4$ ($-60.0$ %),
$110\rightarrow38.8$ ($-64.8$ %) y $154\rightarrow54.5$ ($-64.6$ %), y
los parámetros estructurales de
[\[eq:param-count\]](#eq:param-count){reference-type="eqref"
reference="eq:param-count"} a $4\,688/6\,892/9\,694$, mejorando el Macro
F1 en los tres sistemas. En inferencia, GA+ANFIS A/B/C usan
$0.0022$--$0.0034$ ms/muestra y $0.051$--$0.116$ MB, frente a
$0.2205$ ms y $10.40$ MB de RF ($\sim65\times$--$100\times$ más lento
---casi dos órdenes de magnitud--- y dos órdenes más pesado); DT es el
más ligero ($0.0005$ ms, $0.098$ MB). Por el contrario, GA+FIS degrada
el Macro F1 frente a FIS puro en los tres sistemas ($0.6305$
vs. $0.6616$ en A; $0.8551$ vs. $0.9286$ en B; $0.8648$ vs. $0.9500$ en
C): el AG aporta en la fase de consecuentes ajustables (orden 1), no en
una base estática de orden 0.

## Pruebas estadísticas por rangos

Friedman detecta diferencias significativas en los siete modelos
representativos (MLP Base, GA+ANN, RF, FIS Puro B, GA+FIS B, ANFIS sin
GA B y GA+ANFIS B; $n=25$, $\chi^2=138.051$, $p=2.58\times10^{-27}$) y
en los dieciséis completos ($\chi^2=351.708$, $p=9.23\times10^{-66}$).
De once contrastes pareados de Wilcoxon ($n=25$, precisión completa)
corregidos con Holm--Bonferroni, diez son significativos: RF supera a DT
($p_{\mathrm{Holm}}=1.92\times10^{-4}$) y a GA+ANFIS C
($p_{\mathrm{Holm}}=6.56\times10^{-7}$); DT supera a GA+ANFIS C
($p_{\mathrm{raw}}=2.26\times10^{-3}$,
$p_{\mathrm{Holm}}=4.51\times10^{-3}$); y GA+ANFIS C vs. B no alcanza
significancia ($p_{\mathrm{raw}}=p_{\mathrm{Holm}}=0.2996$). Las mejoras
GA+ANFIS frente a ANFIS sin GA son significativas en A, B y C
($p_{\mathrm{raw}}=5.96\times10^{-8}/1.62\times10^{-4}/3.19\times10^{-5}$;
$p_{\mathrm{Holm}}=6.56\times10^{-7}/6.49\times10^{-4}/1.92\times10^{-4}$),
al igual que las caídas de GA+FIS frente a FIS puro
($p_{\mathrm{raw}}=3.29\times10^{-4}$ en A, $5.96\times10^{-8}$ en B/C;
$p_{\mathrm{Holm}}\le 9.87\times10^{-4}$). Ningún valor $p$ se reporta
como cero literal.

## Pareto, cobertura, ablación y permutación

La Figura [2](#fig:pareto){reference-type="ref" reference="fig:pareto"}
muestra las 12 configuraciones multiobjetivo (`seed`$=10$, `fold`$=1$; 6
Pareto-óptimas en el espacio F1 val., reglas activas y parámetros $TP$).
Como referencia exploratoria de un solo bloque, A con $(0.90,0.05,0.05)$
alcanza $0.9840/0.9886$ (val./test) con 33 reglas; B con
$(0.75,0.15,0.10)$, $0.9841/0.9748$ con 38 (Pareto-óptimo frente a A por
apenas $+0.0001$ en validación, pese a menor F1 en prueba); y C con
$(0.60,0.25,0.15)$, $0.9909/0.9817$ con 48.

![Barrido multiobjetivo (12 configuraciones, `seed`$=10$, `fold`$=1$,
$n=1$). Los rombos con borde negro marcan los 6 puntos Pareto-óptimos en
(F1 val., reglas activas, parámetros $TP$); junto a cada punto se anotan
las reglas activas.](iris_fig02_pareto_frontera.pdf){#fig:pareto
width="98%"}

En los 150 runs GA de `full`, $N_{uncovered}$ fue siempre 0 tras
reparación. El caso preliminar con partición fija (`seed`$=42$, GA+ANFIS
B sin reparar vs. reparado) ilustra su utilidad al reactivar las reglas
#41, #97 y #104: reduce clases descubiertas de 3 a 0 y sube el Macro F1
de $0.9545$ a $0.9793$ (Cuadro [3](#tab:coverage){reference-type="ref"
reference="tab:coverage"}). Pese a carecer de regla propia antes de
reparar, *pomegranate* mantiene F1 $=1.0000$ gracias a los *logits*
lineales compartidos de TSK-1 y la normalización *softmax* de las demás
reglas activas.

::: {#tab:coverage}
  Cultivo                    Reglas antes   Reglas después   F1 antes   F1 después
  ------------------------- -------------- ---------------- ---------- ------------
  *jute* (yute)                   0               1           0.7222      0.9756
  *pomegranate* (granada)         0               1           1.0000      1.0000
  *rice* (arroz)                  0               1           0.7556      0.9744

  : Estudio de caso de reparación de cobertura (partición fija
  preliminar, `seed`$=42$, no K-Fold).
:::

La ablación *leave-one-rule-out*
(Figura [3](#fig:ablation){reference-type="ref"
reference="fig:ablation"}; A: `seed`$=50$/fold 4, 25 reglas; B: 30/4,
40; C: 40/5, 55) muestra que pocas reglas sostienen el desempeño:
12/15/12 críticas ($\overline{\Delta\mathrm{F1}}=0.0428/0.0421/0.0406$),
7/12/16 moderadas y 6/13/27 marginales. Las mayores caídas son R#2
(*apple*, $0.0823$) en A, R#28 (*coffee*, $0.1071$) en B y R#68
(*kidneybeans*, $0.1319$) en C. En GA+ANFIS B (25 bloques, 11 000
predicciones: 10 738 aciertos y 262 errores; matriz completa en `fig07`
suplementaria), domina el par *rice*$\leftrightarrow$*jute*
($78+26=104$, $39.7$ % de los errores), seguido de legumbres
($11$--$17$) y *maize*$\rightarrow$*cotton* ($14$).

![Ablación *leave-one-rule-out* en GA+ANFIS A/B/C (top 3/2/2 por
categoría; referencias $n=1$ independientes), con índice unificado
$t=(R\bmod K)+1$ y
$(R\#)$.](iris_fig05_ablacion_reglas.pdf){#fig:ablation width="88%"}

La Figura [4](#fig:permutation){reference-type="ref"
reference="fig:permutation"} muestra la importancia de permutación
($n=25$ bloques) para cinco modelos del Sistema B (elegido por
parsimonia, dado que C vs. B no difiere tras Holm,
$p_{\mathrm{Holm}}=0.2996$). Humedad ($0.300$--$0.508$), precipitación
($0.188$--$0.362$) y N/P/K ($0.119$--$0.330$) dominan frente a
temperatura ($0.0066$--$0.0816$) y pH ($0.0074$--$0.0700$).

![Importancia por permutación ($\Delta$ Macro F1, $n=25$ bloques) en
cinco modelos del Sistema B. Humedad, lluvia y NPK dominan en todas las
familias
auditadas.](iris_fig08_permutation_importance.pdf){#fig:permutation
width="92%"}

# Discusión {#sec:discusion}

## Precisión bruta frente a interpretabilidad y alcance del AG

En precisión bruta lideran RF ($0.9938$) y DT ($0.9829$); el mejor
sistema neuro-difuso, GA+ANFIS C ($0.9778$; B $0.9761$), queda $1.6$
puntos debajo de RF y $0.5$ de DT. Aunque DT es auditable mediante 34
umbrales ortogonales, no expresa transiciones suaves ni reglas
lingüísticas ante ruido edáfico; RF y GA+ANN ($0.9757$, $2\,216$
parámetros) son cajas negras. El aporte de GA+ANFIS no es superar a
RF/DT en F1 bruto ni en eficiencia frente a DT, sino entregar reglas
"SI ...ENTONCES ..." competitivas y significativamente mejores que su
propia base (ANFIS sin GA), con menor memoria e inferencia que RF
($0.051$--$0.116$ MB y $0.0022$--$0.0034$ ms frente a $10.40$ MB y
$0.2205$ ms).

Los resultados separan claramente dos regímenes del AG: en ANFIS (orden
1), mejora el Macro F1 y poda $60.0$--$64.8$ % de reglas (cumpliendo con
margen el criterio operativo de $\ge 40$ % de poda con $<2$ % de caída);
en FIS puro (orden 0), degrada el F1 en A, B y C al podar una base con
consecuentes constantes fijados por K-Means. En el Sistema C, no existe
evidencia estadística concluyente de mejora ni de sobreajuste al pasar
de B a C ($p_{\mathrm{Holm}}=0.2996$; aunque, sin GA, ANFIS C cae
ligeramente por debajo de B: $0.9659$ vs. $0.9674$), por lo que B
resulta la opción por defecto más parsimoniosa.

## Estabilidad, casos locales e integridad

Los errores de GA+ANFIS B se concentran entre especies cercanas
(*rice*$\leftrightarrow$*jute*: $39.7$ % de los 262 fallos en 11 000
predicciones; legumbres: $11$--$17$), no en ruido aleatorio. En la
estabilidad de poda (suplementaria `rigor02`), el índice de Jaccard
medio entre los 25 bloques es bajo (GA+ANFIS A/B/C: $0.250/0.216/0.216$;
GA+FIS: $0.353/0.324/0.288$), evidenciando la no unicidad de las
máscaras evolutivas ante variables correlacionadas.

Como control de integridad en una fase preliminar (partición fija), un
ANFIS sin entrenar (`epochs`$=0$) reprodujo al FIS puro con diferencia
máxima de $3\times10^{-7}$ en puntajes. Como evidencia de
interpretabilidad *ante-hoc*, se muestran dos reglas decodificadas en
unidades físicas ($c\pm\sigma$) del bloque de referencia GA+ANFIS B
(`seed`$=30$, `fold`$=4$, 1-indexado; etiquetas base $k=1,\ldots,5$):

> **R#28 (*coffee*, $\Delta\mathrm{F1}=0.1071$, crítica):** SI N es Alto
> ($k{=}4$: $103.0\pm68.3$ kg/ha) Y P es Bajo ($k{=}2$:
> $44.2\pm17.8$ kg/ha) Y K es Bajo ($k{=}2$: $66.3\pm47.1$ kg/ha) Y
> Temp. es Medio ($k{=}3$: $29.8\pm16.6\,^\circ$C) Y Humedad es Medio
> ($k{=}3$: $59.8\pm15.3$ %) Y pH es Medio ($k{=}3$: $7.9\pm1.4$) Y
> Lluvia es Medio ($k{=}3$: $192.8\pm97.1$ mm) ENTONCES *coffee*.\
> **R#100 (*rice*, $\Delta\mathrm{F1}=0.0047$, moderada):** SI N es
> Medio ($k{=}3$: $46.2\pm56.9$ kg/ha) Y P es Bajo ($44.2\pm17.8$) Y K
> es Bajo ($66.3\pm47.1$) Y Temp. es Medio ($29.8\pm16.6\,^\circ$C) Y
> Humedad es Alto ($k{=}4$: $77.3\pm10.7$ %) Y pH es Bajo ($k{=}2$:
> $6.5\pm2.2$) Y Lluvia es Medio ($192.8\pm97.1$ mm) ENTONCES *rice*.

Localmente, en dos parcelas de *coffee* del conjunto de prueba ($n=440$)
de ese mismo bloque (`seed`$=30$, `fold`$=4$), GA+ANFIS B acierta en la
muestra 424 (índice 0-based en `test`; confianza $0.999$; R#28 y R#26
con pesos $0.5875$ y $0.2411$) y en la muestra 435 ($0.415$; aunque
R#100 de *rice* pesa $0.2679$ frente a $0.2502$ de R#28), confirmando
que la inferencia emerge de la suma normalizada de reglas en conflicto.

## Coste, limitaciones y reproducibilidad

La búsqueda evolutiva acumuló $67.1$ h de CPU ($50.2$ h GA+ANFIS K-Fold
y $6.4$ h Pareto \[$=56.6$ h, $\approx84$ %\]; GA+ANN $9.8$ h; GA+FIS
$0.6$ h; baselines sin GA $0.1$ h; RF suplementario $21.2$ s, $<0.01$ h)
y, como metaheurística, no garantiza el óptimo global. Evaluar sobre un
único dataset de 2 200 parcelas limita la validez externa; además, los
25 bloques K-Fold comparten datos, por lo que las pruebas por rangos son
pareadas y descriptivas. La importancia por permutación es descriptiva
ante correlación entre variables. El protocolo, semillas,
hiperparámetros y presupuestos están especificados en la
Sección [3](#sec:metodologia){reference-type="ref"
reference="sec:metodologia"}; en esta versión doble ciego se omiten
enlaces e identidades.

# Conclusiones y Trabajo Futuro {#sec:conclusiones}

Se evaluó un sistema neuro-difuso evolutivo (ANFIS + PyGAD) frente a
quince líneas base ---incluidos RF y DT--- en el *Crop Recommendation
Dataset* bajo K-Fold estratificado ($5\times5$ semillas, $n=25$ bloques)
con prueba aislada y métricas $\kappa$/MCC completas. En precisión bruta
lideran RF ($0.9938$) y DT ($0.9829$); entre los modelos difusos,
GA+ANFIS A/B/C logran $0.9740$, $0.9761$ y $0.9778$ con $60.0$--$64.8$ %
menos reglas y mejora significativa sobre ANFIS sin GA, mientras que
GA+FIS degrada a FIS puro, acotando el beneficio del AG a los sistemas
de orden 1.

La ablación de reglas, la importancia por permutación (humedad, lluvia y
NPK dominantes en cinco modelos) y la auditoría de confusiones confirman
que la explicabilidad es cuantificable, pero con baja estabilidad
Jaccard ($0.216$--$0.250$) y alto coste evolutivo ($67.1$ h CPU,
$\approx84$ % en GA+ANFIS). Como trabajo futuro se plantea validar en
datos externos, estudiar calibración de confianza por muestra, comparar
explicaciones ante-hoc y post-hoc, y reducir el coste de búsqueda
mediante parada temprana e inicialización guiada.

::: credits
### 

Los autores declaran no tener conflictos de intereses relacionados con
el contenido de este artículo.
:::
