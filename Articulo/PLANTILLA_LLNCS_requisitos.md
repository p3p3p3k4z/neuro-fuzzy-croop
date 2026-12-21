# Requisitos de la plantilla Springer LLNCS y cumplimiento del artículo

> **Propósito:** referencia legible (Markdown) de los requisitos de la plantilla
> `LaTeX2e+Proceedings+Templates+download/` y del congreso **COMIA 2027**, con una
> lista de cumplimiento del artículo `Articulo/articulo.tex`. Pensado para que otro
> agente pueda hacer correcciones o mejoras sin tener que releer el PDF original.
>
> **Fuentes:** `llncsdoc.pdf` (clase `llncs` v2.24, 29-ene-2024), `readme.txt`,
> `samplepaper.tex`, y la guía de autores de <https://comia.com.mx/2027/autores>.
> La conversión a texto de `llncsdoc.pdf` está en `llncsdoc_txt.txt` (junto a la
> plantilla).

---

## 1. Requisitos de la clase `llncs` (Springer)

### 1.1 Instalación y área de impresión
- Copiar `llncs.cls` a un directorio buscado por LaTeX (árbol `texmf` o el
  directorio de trabajo). ✅ *El artículo copia `llncs.cls` y `splncs04.bst` a `Articulo/`.*
- El área de impresión es **122 mm de ancho × 193 mm de alto**.
- **No usar comandos que modifiquen el layout** (`\textheight`, `\vspace`,
  `\baselinestretch`, etc.); los ajustes manuales deben limitarse a casos muy
  excepcionales. ✅ *El artículo no usa ninguno de esos comandos. El único
  `\setlength` es `\tabcolsep` dentro de tablas (espaciado local de columnas,
  aceptable).*

### 1.2 Encabezado: título
```latex
\title{<título>}
```
- Todas las palabras en mayúscula **excepto** conjunciones, preposiciones y
  artículos (a menos que al inicio). *Regla escrita para inglés; en español rige
  la convención de tipo oración (solo la primera palabra y nombres propios).*
- **Sin punto final** en el título. ✅
- Título largo de varias líneas: usar `\\` explícito.
- Agradecimientos de financiamiento: `\thanks{}` **dentro de `\title{}`** (no
  dentro de `\author` ni `\institute`, ya que no se admiten ahí).
- Título abbreviado para el encabezado corriente: `\titlerunning{...}`. ✅
- Subtítulo opcional: `\subtitle{...}`.

### 1.3 Autores
```latex
\author{Nombre1 \and Nombre2}
```
- Separar autores con `\and`. ✅
- Adjuntar afiliación con `\inst{<n>}`; varias afiliaciones separadas por coma
  (`\inst{2,3}`). ⚠️ *Los autores son placeholders (doble ciego); en la versión
  final conviene añadir `\inst{1}`.*
- ORCID con `\orcidID{<id>}`. ⚠️ *Pendiente para la versión final (cámara-lista).*
- Nombre(s) de pila **antes** del apellido; apellidos compuestos con espacio
  irrompible (`Jos~Martinez~Perez`) o llaves (`Jos{Martinez Perez}`).
- Lista abbreviada para el encabezado: `\authorrunning{...}`. ✅

### 1.4 Afiliaciones
```latex
\institute{<institución1> \and <institución2>}
```
- Varias afiliaciones separadas por `\and` (numeración automática).
- Dentro de `\institute` se pueden usar `\email{...}` y `\url{...}`. ✅
- Si varios autores comparten afiliación, verificar que el orden de los correos
  coincida con el orden de los autores.
- **Ojo:** los correos incluidos en elpaper se incrustan en los metadatos de la
  versión en línea. ⚠️ *Para el envío doble ciego a CMT deben eliminarse.*

### 1.5 formateo del encabezado
- `\maketitle` formatea el encabezado; omitirlo produce texto vacío. ✅

### 1.6 Resumen y palabras clave
```latex
\begin{abstract}
  <texto del resumen>
  \keywords{Primera \and Segunda \and Tercera}
\end{abstract}
```
- El resumen va en el entorno `abstract`. ✅
- **Las palabras clave van DENTRO del entorno `abstract`** y se separan con
  `\and`; la primera letra de cada una en mayúscula. ✅
- El separador se renderiza como punto medio (·). ✅

### 1.7 Cuerpo del paper
- No se requiere codificación específica; se pueden usar los comandos de la clase
  `article`. ✅
- Caracteres matemáticos especiales de `llncs`: `\grole` (>), `\lid` (<), `\gid`
  (>), `\getsto` (←), y caracteres blackboard `\bbbc`, `\bbbf`, … (solo en modo
  matemático). *No usados en el artículo.*

### 1.8 Teoremas, definiciones y pruebas (entornos predefinidos)
- Con encabezado en negrita y texto en cursiva: `theorem`, `lemma`,
  `corollary`, `definition`, `proposition`.
- Con encabezado en negrita y texto roman: `case`, `conjecture`, `example`,
  `exercise`, `note`, `problem`, `property`, `question`, `remark`, `solution`.
- Sin numeración, encabezado en cursiva y texto roman: `claim`, `proof` (cuadro
  final opcional con `\qed`).
- Entornos personalizados con `\spnewtheorem` / `\spnewtheorem*`.
- *El artículo no usa entornos de teorema (no son necesarios).*

### 1.9 Créditos y agradecimientos
```latex
\begin{credits}
  \subsubsection{\ackname} <agradecimientos>
  \subsubsection{\discintname} <declaración de intereses>
\end{credits}
```
- Colocar al **final del paper, justo antes de las referencias**. ✅
- `\ackname` genera el encabezado "Acknowledgments" (opcional).
- `\discintname` genera "Disclosure of Interests" (**obligatorio**: declarar
  conflictos de intereses). ✅

### 1.10 Referencias
- Se prefieren **números árabes** `[1]`, `[3–5]` (usar `\cite` / `\bibitem` sin
  opción `citeauthoryear`). ✅ *`splncs04` usa números.*
- Usar **BibTeX** con el estilo `splncs04.bst`:
  ```latex
  \bibliographystyle{splncs04}
  \bibliography{referencias}
  ```
  ✅
- Los **DOI** deben ir en el campo `doi` de la base `.bib`; BibTeX los añade
  automáticamente. ✅
- Sin BibTeX, el DOI se pone con `\doi{<DOI>}` (se expande a `https://doi.org/<DOI>`).
- Opción de clase `citeauthoryear` para sistema autor/año (no usada).

### 1.11 Opciones de clase obsoletas (mencionadas por completitud)
`orivec`, `envcountsame`, `envcountreset`, `envcountsect`, `openbib`, `oribibl`.
*No se usan.*

---

## 2. Requisitos de COMIA 2027 (19° Congreso Mexicano de IA)

| Requisito | Detalle | Estado |
|---|---|---|
| Idioma | Inglés **o español** | ✅ Español |
| Extensión | **No exceder 12 páginas** | ✅ 12 páginas |
| Formato | Springer (plantilla Word o LaTeX) | ✅ LLNCS |
| Revisión | **Doble ciego**: sin nombres, afiliación ni auto-referencias | ⚠️ Pendiente de anonimizar |
| Envío | Microsoft CMT (cuenta con correo institucional) | ⚠️ Pendiente (lo hace el autor) |
| Publicación (español) | Número especial de *Research in Computing Science* | — |
| Publicación (inglés) | Springer CCIS | — |
| Fecha límite envío | **17 de enero de 2027** (AoE) | — |
| Notificación | 28 de febrero de 2027 | — |
| Cámara-lista | 14 de marzo de 2027 | — |
| Congreso | 19–23 de abril de 2027, Guadalajara | — |

---

## 3. Lista de cumplimiento del artículo

| # | Requisito | Estado | Nota |
|---|---|---|---|
| 1 | `\documentclass{llncs}` | ✅ | `articulo.tex` usa `[runningheads]{llncs}` |
| 2 | Sin comandos de layout global | ✅ | Solo `\tabcolsep` en tablas |
| 3 | `\title` sin punto final | ✅ | |
| 4 | `\titlerunning` | ✅ | |
| 5 | Autores separados por `\and` | ✅ | Placeholders |
| 6 | `\inst{}` en autores | ⚠️ | Añadir en versión final (doble ciego ahora) |
| 7 | `\orcidID{}` | ⚠️ | Pendiente cámara-lista |
| 8 | `\authorrunning` | ✅ | |
| 9 | `\institute` con `\email` | ✅ | Eliminar en envío ciego |
| 10 | `\maketitle` | ✅ | |
| 11 | Resumen en `abstract` | ✅ | |
| 12 | `\keywords` **dentro** de `abstract`, con `\and` | ✅ | |
| 13 | Entorno `credits` antes de referencias | ✅ | `\ackname` + `\discintname` |
| 14 | "Disclosure of Interests" presente | ✅ | Obligatorio |
| 15 | `\bibliographystyle{splncs04}` + BibTeX | ✅ | |
| 16 | DOI en campo `doi` del `.bib` | ✅ | |
| 17 | Citas con números árabes | ✅ | |
| 18 | ≤ 12 páginas | ✅ | Exactly 12 |
| 19 | Compila sin errores/sobrellenados | ✅ | 0 errores, 0 overfull |
| 20 | Doble ciego (sin autores/afiliación) | ⚠️ | Instrucciones en `src/portada/portada.tex` |

**Leyenda:** ✅ cumple · ⚠️ pendiente (por diseño: placeholders / doble ciego / corrida `full`).

---

## 4. Notas y decisiones de diseño

1. **Mayúsculas en el título.** La regla de `llncsdoc` ("todas las palabras en
   mayúscula…") está escrita para inglés. El artículo usa español, por lo que
   aplica la convención de **tipo oración** (solo la primera palabra y nombres
   propios en mayúscula), correcta para español y para *Research in Computing
   Science*.
2. **`Keywords` / `Acknowledgments` / `Disclosure of Interests` en inglés.** Son
   los encabezados por defecto de la clase `llncs` (`\keywords`, `\ackname`,
   `\discintname`). Se conservan por seguir estrictamente la plantilla; el
   resto del artículo está en español (`Resumen` sí se traduce vía `babel`).
3. **Tablas con `\scriptsize` / `\footnotesize` / `\tabcolsep`.** Ajustes locales
   de tabla, permitidos; no alteran el área de impresión.
4. **Paquetes adicionales** (`babel` español, `csquotes`, `graphicx`, `amsmath`,
   `booktabs`, `tabularx`, `float`, `hyperref` con `hidelinks`): no prohibidos por
   `llncs` y compatibles con la clase.

---

## 5. Pendientes antes de enviar

1. **Anonimizar** para CMT: `\author{Autor Anónimo}` + comentar `\institute{}`
   (ver nota en `src/portada/portada.tex`).
2. **Cámara-lista (14 mar 2027):** nombres reales, `\inst{1}`, `\orcidID{}`,
   correos.
3. **Corrida `full`:** regenerar figuras/tablas con `--tag full` y sustituir
   `<PENDIENTE_FULL>`.
4. **Agradecimientos:** completar `<PENDIENTE: número de proyecto o beca>`.
