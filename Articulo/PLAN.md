# Plan del artículo científico — COMIA 2027

**Convocatoria:** 19° Congreso Mexicano de Inteligencia Artificial (COMIA 2027), Guadalajara, 19–23 abril 2027.
**Fecha límite de envío:** 17 de enero de 2027 (AoE). Notificación: 28 feb. Cámara-lista: 14 mar.
**Formato:** español, ≤ 12 páginas, plantilla Springer (LLNCS). Revisión doble ciego (enviar sin autores ni afiliación).
**Publicación esperada:** número especial de *Research in Computing Science* (trabajos en español).

---

## Decisiones acordadas

| Decisión | Elección |
|---|---|
| Fuente de resultados | Escribir con artefactos `standard` (1 semilla × 5 folds) y actualizar cuando termine la corrida `--mode full` (~12 h más). Marcadores `<PENDIENTE_FULL>` en lo dependiente de `full`. |
| Autoría | Bloque con placeholders; versión sometida anónima (doble ciego). |
| Bibliografía | Búsqueda web verificada; `.bib` con estilo `splncs04`. |
| Estructura | Modular, espejo de `reporte/`: maestro + `src/portada/` + `src/secciones/`. |

## Estructura modular

```
Articulo/
├── PLAN.md                     ← este archivo
├── articulo.tex                ← maestro (\documentclass[runningheads]{llncs})
├── articulo.md                 ← VERSIÓN MARKDOWN DE TRABAJO (para editar con agentes)
├── PLANTILLA_LLNCS_requisitos.md ← requisitos de la plantilla + lista de cumplimiento
├── referencias.bib             ← bibliografía verificada (splncs04)
├── figures/                    ← figuras vectoriales (PDF) generadas por src/paper_figures.py
└── src/
    ├── portada/portada.tex     ← título, autores (placeholders), abstract, palabras clave
    ├── secciones/
    │   ├── seccion1_introduccion.tex
    │   ├── seccion2_trabajos_relacionados.tex
    │   ├── seccion3_metodologia.tex
    │   ├── seccion4_resultados.tex
    │   ├── seccion5_discusion.tex
    │   └── seccion6_conclusiones.tex
    └── tablas/
        ├── tabla_M1_comparativa_maestra.tex
        ├── tabla_M2_pareto_significancia.tex
        └── tabla_M3_criticidad_reglas.tex
```

### Flujo Markdown ↔ LaTeX

- **`articulo.md`** es la versión de trabajo para que los agentes editen el
  contenido (texto, tablas, citas `[@clave]`, matemáticas `$...$`, figuras por
  referencia). Es un espejo fiel de `articulo.tex` + `src/`.
- Para **volver a LaTeX** tras editar el Markdown: volcar los cambios a los
  `.tex` correspondientes (el Markdown no compila por sí solo; el PDF se genera
  desde `articulo.tex`). Las claves `[@clave]` del Markdown coinciden con las
  entradas de `referencias.bib`.
- Validación rápida del Markdown: `pandoc articulo.md -t latex -o /tmp/x.tex`.

## Mapeo desde el reporte (fuente principal)

| Origen (`reporte/src/secciones/`) | Destino |
|---|---|
| `seccion1_introduccion.tex` (teoría ANN/difusa/GA) | Introducción condensada + fundamentos en Metodología |
| `seccion2_metodologia.tex` | `seccion3_metodologia.tex` |
| `seccion3_resultados.tex` (21 figuras → 6–8) | `seccion4_resultados.tex` + tablas M1/M2/M3 |
| `seccion4_discusion.tex` | `seccion5_discusion.tex` |
| `seccion5_limitaciones` + `6_conclusiones` + `7_trabajo_futuro` | `seccion6_conclusiones.tex` |
| *(no existe)* | `seccion2_trabajos_relacionados.tex` (búsqueda bibliográfica) |

## Correcciones que el artículo nacerá aplicando (matriz D1–D28)

Basado en `docs/plan_correcciones_D1_D28.md` y `docs/paper_audit_plan.md`:

- No afirmar significancia de Wilcoxon (con `standard`, p mínimo = 0.0625); solo Friedman es significativo (p = 0.000383).
- Pareto en **Validation** (no Test); dominancia solo entre los 12 puntos evaluados (fold 1, semilla 10).
- "Reducción del **59.82 %** (casi 60 %)" en vez de "superior al 60 %".
- ANFIS sin GA: **C (0.9703) > B (0.9638)** en F1 medio — sin contradicciones.
- Ablación: ΔF1 críticas 0.063–0.101; marginales ≈0 (no exactamente 0); etiquetar 1 fold/semilla.
- Cobertura por cultivo = estudio de caso de partición fija Avance 2 (no K-Fold).
- Distinguir semilla de partición (42) vs semilla experimental (10 en `standard`).
- No comparar RF (Avance 2) contra GA+ANFIS (K-Fold) cruzando protocolos.
- Etiquetar figuras/tablas de Avance 1/2 como partición fija no comparable con K-Fold.

## Figuras y tablas

- Generadas con `src/paper_figures.py --tag standard` (regenerar con `--tag full` al terminar la corrida).
- 8 figuras principales + 3 de rigor (CD Friedman-Nemenyi, estabilidad de poda, calibración).
- Tablas maestras M1 (comparativa 15 modelos), M2 (Pareto + pruebas), M3 (criticidad de reglas).

## Fases de ejecución

1. **Fase 0:** verificación de plantilla (compila, 3 pág.) y lectura de correcciones D1–D28. ✅
2. **Fase 1:** esqueleto modular (`articulo.tex` + `src/portada/` + `src/secciones/`). ✅
3. **Fase 2:** redacción condensada ≤12 pág. aplicando D1–D28. ✅
4. **Fase 3:** bibliografía verificada (`referencias.bib`). ✅
5. **Fase 4:** figuras/tablas (`paper_figures.py`). ✅
6. **Fase 5:** compilación 0 errores, ≤12 pág., auditoría cifra por cifra. ✅ (pendiente actualización con `full`).

---

## Estado actual (2026-12-20)

- **`articulo.pdf`: 12 páginas**, compila con `pdflatex` + `bibtex` sin errores ni
  referencias indefinidas, 0 cajas sobrellenadas.
- **Modo de artefactos:** `standard` (1 semilla experimental × 5 folds). Las cifras
  dependientes de la corrida `full` están marcadas `<PENDIENTE_FULL>`.
- **Figuras incluidas (3):** `fig01` (boxplot Macro F1), `fig02` (Pareto),
  `fig05` (ablación). Las demás (`fig03`, `fig04`, `fig06`–`fig08`, `rigor01`–`03`)
  están generadas en `figures/` y disponibles si se recuperan espacio.
- **Tablas incluidas (3):** Cuadro 1 (universos de discurso), Cuadro 2 (M1,
  comparativa maestra de 15 modelos), Cuadro 3 (cobertura por cultivo). Las tablas
  M2 (Pareto + pruebas) y M3 (criticidad de reglas) están en `src/tablas/` pero no se
  incluyeron por límite de páginas (su contenido va en figuras y prosa).
- **Bibliografía:** 9 entradas verificadas (estilo `splncs04`).

### Pendientes antes de enviar a CMT

1. **Doble ciego:** sustituir el bloque `\author{}` por autor anónimo y comentar
   `\institute{}` (ver nota en `src/portada/portada.tex`).
2. **Cámara-lista (14 mar 2027):** completar nombres reales, ORCID y correos.
3. **Corrida `full`:** al terminar, regenerar figuras/tablas con
   `python3 src/paper_figures.py --tag full` y sustituir `<PENDIENTE_FULL>`
   (Wilcoxon con 25 bloques, medias agregadas).
4. **Agradecimientos:** completar el `<PENDIENTE: número de proyecto o beca>`.
5. **Fecha límite de envío:** 17 de enero de 2027 (AoE) vía Microsoft CMT.
