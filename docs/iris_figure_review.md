# Auditoría de legibilidad y daltonismo — serie Iris

Fecha de auditoría: 2026-12-23  
Objeto: 13 figuras de `paper/iris_figures/` (39 archivos PDF/SVG/PNG 300 dpi),
generadas por `src/iris_paper_figures.py --tag full`.

## 1. Método

1. Renderizado de los 13 PNG a 300 dpi y revisión visual de cada uno a su
   tamaño final de 7.1 in de ancho (sin reducción previa).
2. Prueba de escala de grises (luma Rec.709) y simulación de visión
   protanópica, deuteranópica y tritanópica con las matrices de Machado et al.
   (2009), severidad 1.0, mediante un script temporal en
   `/tmp/opencode/iris_audit.py` con PIL/NumPy (sin nuevas dependencias).
3. Comprobación de contraste WCAG de la paleta contra blanco puro.
4. Comprobación de artefactos: dimensiones, dpi, texto vectorial editable y
   fuentes incrustadas con `pdfinfo` y `pdffonts`.
5. Revisión de posibles solapamientos, recortes, orden de capas y coherencia
   entre figuras.

## 2. Contraste de la paleta

| Color | Hex | Contraste vs `#FFFFFF` | Lectura |
|---|---|---:|---|
| Tinta principal | `#282828` | 14.74:1 | Texto de alta prioridad |
| Tinta secundaria | `#3C3836` | 11.60:1 | Todo el texto, ticks, ejes |
| Neutro MLP | `#665C54` | 6.51:1 | Marcadores y texto auxiliar |
| Neutro medio | `#7C6F64` | 4.87:1 | Categoría marginal, centros iniciales |
| Sistema A | `#458588` | 4.23:1 | Apto para marcas (≥3:1); no para texto |
| Sistema B | `#B16286` | 4.23:1 | Apto para marcas (≥3:1); no para texto |
| Sistema C | `#CC241D` | 5.47:1 | Apto para marcas y texto de énfasis |
| GA+ANN | `#D65D0E` | 3.87:1 | Apto para marcas (≥3:1); nunca texto |
| RF auxiliar | `#504945` | 8.82:1 | Barras/marcas |
| Rejilla | `#D5C4A1` | 1.72:1 | Elemento decorativo, no semántico |

Conclusión de contraste: todo el texto de la serie es `#3C3836`/`#282828`
(≥11.6:1). Los colores de sistema y naranja superan 3:1 para marcas gráficas;
se evita su uso como texto. `PLACEHOLDER` usa `#CC241D` en negrita 10.5 pt
(5.47:1). Las líneas de rejilla y los conectores tenues son auxiliares y
siempre hay un marcador, barra o etiqueta que transporta el dato.

## 3. Hallazgos en escala de grises y daltonismo

### Hallazgo transversal

Los colores A (`#458588`), B (`#B16286`) y `#7C6F64` tienen luminancia casi
idéntica en gris (114, 126 y 114 en luma sRGB). Bajo simulación deutan/protan,
A y B también convergen hacia tonos azul-gris/oliva. Por tanto, **ninguna
figura usa el color como único canal**:

- filas/paneles con etiqueta directa (`Sistema A/B/C`, `GA+ANFIS A/B/C`,
  `FIS Puro B`, etc.);
- formas y rellenos distintos por familia (círculo abierto vs rombo lleno,
  triángulo, cuadrado abierto, etc.);
- estilos de línea sólida/discontinua/punteada por sistema o familia;
- tramas únicas por sistema, categoría o familia;
- texto de valores y leyendas junto a los datos.

### Revisión figura por figura

| Figura | Prueba en gris / CVD | Resultado y corrección aplicada |
|---|---|---|
| `fig01` | Gris + deutan | Filas etiquetadas; panel a distingue familia por marcador/relleno y panel b por forma + etiqueta de par. **Corregido:** las etiquetas numéricas de la derecha se solapaban con los marcadores de mayor F1 (DT, GA+ANN). Se movieron a una columna fija (`x=1.006`) con `xlim` hasta `1.070`, dejando separación clara. |
| `fig02` | Gris + deutan | A/B/C se distinguen por estilo de línea (sólida/discontinua/punteada) además del color; Pareto por tamaño + borde negro. **Corregido:** etiquetas `W1` de B y C quedaban apiladas y ambiguas; se recolocó `C-W1` arriba-derecha y se añadió fondo blanco semitransparente a las etiquetas. |
| `fig03` | Gris + deutan | Antes/después distinguidos por círculo abierto vs cuadrado lleno, no solo por color; recuperados con borde negro, fila en negrita, `*` y texto de delta. En deutan el naranja `#D65D0E` vira a oliva, pero el grosor de línea (1.5 vs 1.0), el borde del marcador y las anotaciones mantienen la lectura. **Corregido:** se evitó que las anotaciones se mezclaran con la caja de resumen y se ubicó la caja en la zona vacía superior izquierda. |
| `fig04` | Gris + deutan | Paneles separados por sistema con título; tramas `///`, `\\\`, `xx` y celdas vacías blancas. En gris los tres sistemas siguen diferenciados por trama y panel. **Corregido:** títulos en dos líneas para evitar desbordes y leyenda inferior con las tres tramas + `Podada`. |
| `fig05` | Gris + deutan | Categorías con trama `///` (Crítica), `...` (Moderada) y `xx` (Marginal); leyenda con título; valores numéricos junto a barras y `0.000` explícito en deltas nulos. En gris se distingue la trama y la longitud. |
| `fig06` | Gris + deutan | Paneles por sistema con título; centros iniciales = círculo abierto; optimizados = rombo lleno con borde oscuro; σ en línea tenue. En deutan los tres paneles se leen por título y forma. **Corregido:** etiquetas de variables solo en el primer panel para no repetir ruido y evitar colisiones; leyenda única arriba. |
| `fig07` | Gris + deutan | Escala secuencial monótona en luminancia; celdas vacías en blanco; texto de celda con blanco/`#3C3836` según contraste local. Verificado que `500` y `26`/`78` siguen legibles en gris. **Corregido:** tamaño de los conteos dentro de celda subido a 5.2/5.4 pt para impresión. |
| `fig08` | Gris + deutan | **Corrección crítica:** GA+ANN (`#D65D0E`) y GA+ANFIS B (`#B16286`) compartían la trama `///` y tenían luminancia gris casi igual (~120 vs 126), por lo que se confundían en gris. Se reasignaron tramas únicas a las familias: RF `++`, GA+ANN `..`, FIS Puro `||`, ANFIS sin GA `\\\`, GA+ANFIS `///`. Verificado en gris: las cinco series son distinguibles por trama. |
| `rigor01` | Gris + deutan | Seis modelos con marcadores distintos (rombo, cruz, cuadrado abierto, círculo lleno, círculo abierto, triángulo) y etiquetas directas; corchetes `n.s.` junto a rangos. **Corregido:** la etiqueta `CD Nemenyi` estaba pegada al eje/tope superior; se movió a la derecha del corchete de CD, centrada verticalmente, sin recorte. |
| `rigor02` | Gris + deutan | Panel a con filas etiquetadas y puntos de 25 bloques; panel b usaba solo color + sólida/discontinua, de modo que A/B/C dentro de una familia dependían del color. **Corregido:** se añadieron marcadores por sistema (A círculo, B cuadrado, C triángulo) a las curvas ECDF y a la leyenda, además de la línea sólida/discontinua por familia. Se añadió el encabezado `media` sobre la columna de valores y se aclaró el eje x (`Fracción de bloques con la regla activa`). |
| `rigor03` | Gris + deutan | Placeholder textual de alto contraste; sin puntos ni curvas inventadas. En gris el mensaje sigue legible. **Corregido:** fondos blancos locales para que la diagonal no cruce el texto y caja de estado explícita. |
| `concept01` | Gris + deutan | Los acentos de color son decorativos y cada caja tiene título y contenido textual; en gris se conserva toda la información. Sin cambios de accesibilidad pendientes. |
| `concept02` | Gris + deutan | Panel 1 con etiquetas de modelo directas por fila; panel 2 con trama `///` (reglas) vs `...` (parámetros); panel 3 con signo, dirección de barra, trama y valores. **Corregido:** en panel 1 las etiquetas numéricas tocaban los marcadores → columna fija `x=0.995`; en panel 2 se añadieron los valores K en los ticks (`A K=3`, etc.); en panel 3 las etiquetas negativas se pegaban a los nombres del eje y los ticks se amontonaban → se amplió `xlim` a `[-0.158, 0.068]`, se separaron las etiquetas y se dejaron ticks legibles `−0.10` y `0.00`. |

## 4. Legibilidad a tamaño final

- Tamaño comprobado: PNG de 2130 px de ancho = 7.1 in a 300 dpi; alturas
  entre 900 y 1905 px según figura.
- Texto principal y ticks: 6.1–8.0 pt; etiquetas de eje 7.0–8.0 pt.
- Texto secundario pequeño: 5.4–5.9 pt solo en valores duplicados por la
  geometría (conteos dentro de celdas de la matriz, valores sobre barras,
  etiquetas `W1`–`W4` junto a puntos, encabezado `media`). Aun así se leen a
  100 % en los PNG de 300 dpi; se revisó que no tocaran líneas de datos ni
  bordes.
- No se detectaron etiquetas cortadas, títulos fuera de lienzo ni solapes de
  leyendas tras las correcciones. Los textos largos usan cajas blancas con
  borde `#D5C4A1` para separarse de la rejilla.
- Formato vectorial: los PDF tienen una página, ancho 511.2 pt (7.1 in),
  fuentes TrueType incrustadas (DejaVu Sans / DejaVu Sans Bold); los SVG
  conservan texto editable (`<text>`).

## 5. Verificación de datos y honestidad gráfica

- `fig03`: los 22 pares de F1 y los conteos de reglas activas provienen de los
  vectores del run `Coverage Ablation`; pomegranate aparece con `0→1 regla
  activa` porque su F1 es 1.0 antes y después y no se inventa un delta de F1.
- `fig05`: solo se grafican 7 reglas por sistema (top 3/2/2 por categoría) y
  se indica que el total evaluado es 25/40/55; los deltas nulos se muestran
  como `0.000` con barra vacía.
- `fig07`: la matriz reconcilia 11 000 muestras (10 738 aciertos + 262
  errores); no hay celdas con valores no respaldados por la auditoría.
- `rigor03`: el placeholder está marcado explícitamente y no presenta datos
  ficticios; el hook queda documentado en el contrato.
- `concept02`: las cifras del footer coinciden con fig01, fig03 y fig04
  (GA+ANFIS 0.974–0.978; DT 0.983; poda ≈60–65 %; cobertura 0.9545→0.9793;
  3 cultivos recuperados).

## 6. Re-validación tras recuperación (`7.1 in` y preset LLNCS `4.8 in`)

Fecha de re-validación: 2026-12-23 (segunda pasada).

- Se re-ejecutó la validación de luminancia en escala de grises (Rec.709) y
  simulación CVD de Machado et al. (2009), severidad 1.0 (protán, deután,
  tritán), sobre las 12 figuras modificadas de `paper/iris_figures/` (`7.1 in`,
  2130 px a 300 dpi) y las 4 candidatas LLNCS de `paper/iris_figures_llncs/`
  (`4.8 in`, 1440 px a 300 dpi): `fig01` (`2×1`, `1440×1860`), `fig02`
  (`1440×740`), `fig05` (`1440×1237`) y `fig08` (`1440×922`).
- Resultado cuantitativo de conservación de tinta oscura (`luma < 0.7`) entre escala
  de grises y `[protán, deután, tritán]`: variación máxima `≤ 0.0003` en todas
  las figuras (p. ej. `fig01` `4.8 in`: `ink=0.0513`, CVD
  `[0.0513, 0.0513, 0.0513]`; `fig08` `4.8 in`: `ink=0.2122`, CVD
  `[0.2122, 0.2122, 0.2122]`). **Nota metodológica:** esta métrica de tinta
  oscura *no* mide diferenciación cromática entre series; la accesibilidad CVD
  real proviene de la codificación redundante (tramas únicas, marcadores y
  estilos de línea verificados visualmente). Las tramas únicas de `fig08` (`++`, `..`, `||`,
  `\\\`, `///`) se mantuvieron intactas.
- Correcciones de la segunda pasada verificadas: `fig01` con RF (modelo 16),
  *mathtext* científico en `p Wilcoxon (crudo)` y sin recorte derecho; `fig02`
  con `Pesos (w1 F1 val / w2 reglas / w3 params)` y `W3=0.60/0.25/0.15`;
  `fig03` con línea base `GA+ANFIS B (sin rep.)` y `0→1` regla en
  `jute*`/`rice*`/`pomegranate*`; `fig04`/`fig05` con indexación unificada
  `t=(R mod K)+1 (R#)` y `n=1`; `fig06` con `linspace uniforme`, `± σ`
  escalonado y leyenda `ncol=2`; `rigor02` con mini-leyendas por panel;
  `rigor03` con fórmulas *mathtext*; `concept01` con `Validación` separada de
  `Test aislado`; `concept02` con `n=25` vs. `n=1` y paleta neutra.

## 7. Conclusión

La serie cumple el contrato de accesibilidad y legibilidad para publicación:
paleta Gruvbox de alto contraste sobre blanco puro, codificación redundante
(color + forma + relleno + línea/trama + etiqueta), contraste de texto
≥11.6:1, y verificación en escala de grises y en las tres simulaciones de
daltonismo. Las correcciones de esta auditoría están incorporadas en
`src/iris_paper_figures.py` y en los artefactos finales de
`paper/iris_figures/` y `paper/iris_figures_llncs/`.
