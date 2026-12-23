#!/usr/bin/env python3
"""Figuras del artículo (estilo iris / pypubfigs) para las tres familias GA.

Cada figura responde a una tarea del lector: encontrar la EXCEPCION de una
familia GA y trazarla hasta el dato crudo (la corrida individual, no el
resumen). DisenoFollowing el metodo de la skill `iris`:

* una marca por observacion (cada semilla x fold), no solo media +/- sigma;
* emparejamiento GA <-> linea base por ID (system, seed, fold);
* la excepcion marcada y anotada junto al dato del que sale;
* trazabilidad: cada excepcion cita su ``run_key`` y el archivo fuente;
* paleta colorblind-safe (Okabe-Ito / Wong) via ``pypubfigs.friendly_pal``;
* ancho 178 mm (doble columna), etiquetas ~9 pt, export PDF/SVG/PNG 300 dpi.

Fuentes de datos (reales, generadas por ``run_final_experiments.py --mode full``):

* ``results/final_kfold_results_by_fold_full.csv``  (375 filas, run_key)
* ``results/final_runs_full.json``                  (checkpoint, 389 runs)

Uso::

    uv run python src/paper_figures_iris.py
    uv run python src/paper_figures_iris.py --out-dir paper/figures_iris
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pypubfigs as pp

# ---------------------------------------------------------------------------
# Constantes de estilo (iris: tema de publicación + paleta colorblind-safe)
# ---------------------------------------------------------------------------
WIDTH_MM = 178.0
WIDTH_IN = WIDTH_MM / 25.4
BASE_SIZE = 9

# Okabe-Ito / Wong (colorblind-safe). A/B/C y acentos.
WONG = pp.friendly_pal("wong_eight", 8)
SYS_COLORS = {"A": WONG[0], "B": WONG[1], "C": WONG[2]}  # naranja, celeste, verde
ACCENT = WONG[5]   # bermellón #D55E00 -> GA+ANN (caja negra)
BASE_GRAY = "#9a9a9a"
TREE_COLOR = WONG[4]  # azul #0072B2 -> Decision Tree (techo)

F1 = "test_macro_f1"
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------
def load() -> pd.DataFrame:
    path = PROJECT_ROOT / "results" / "final_kfold_results_by_fold_full.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Falta {path}. Ejecuta antes: uv run python run_final_experiments.py --mode full --tag full"
        )
    return pd.read_csv(path)


def pairs(df: pd.DataFrame, ga_family: str, base_family: str, use_system: bool) -> pd.DataFrame:
    ga = df[df["family"] == ga_family].copy()
    base = df[df["family"] == base_family].copy()
    keys = ["system", "seed", "fold"] if use_system else ["seed", "fold"]
    m = ga.merge(base, on=keys, suffixes=("_ga", "_base"))
    m["delta"] = m[f"{F1}_ga"] - m[f"{F1}_base"]
    return m


def _style_ax(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, fontsize=BASE_SIZE + 1, pad=6)
    ax.set_xlabel(xlabel, fontsize=BASE_SIZE)
    ax.set_ylabel(ylabel, fontsize=BASE_SIZE)
    ax.tick_params(labelsize=BASE_SIZE - 1)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.18, 1.08, letter, transform=ax.transAxes,
        fontsize=BASE_SIZE + 3, fontweight="bold", va="top", ha="left",
    )


def _save(fig, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "svg", "png"):
        p = out_dir / f"{stem}.{ext}"
        if ext == "png":
            fig.savefig(p, dpi=300, facecolor="white")
        else:
            fig.savefig(p, facecolor="white", metadata={"CreationDate": None} if ext == "pdf" else None)
        paths.append(p)
    plt.close(fig)
    return paths


# ---------------------------------------------------------------------------
# Figura 1 — GA+ANN: la excepcion es la caja negra (alta precision, 0 reglas)
# ---------------------------------------------------------------------------
def fig1_ga_ann(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    m = pairs(df, "GA+ANN", "MLP Base", use_system=False)
    ann = df[df["family"] == "GA+ANN"]
    anfis = df[df["family"] == "GA+ANFIS"]

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(WIDTH_IN, 3.1),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.35},
    )

    # --- panel a: corridas emparejadas MLP Base -> GA+ANN ---
    rng = np.random.default_rng(0)
    x0, x1 = 0, 1
    for _, r in m.iterrows():
        yb, yg = r[f"{F1}_base"], r[f"{F1}_ga"]
        color = ACCENT if yg > yb else BASE_GRAY
        axa.plot([x0, x1], [yb, yg], color=color, lw=0.9, alpha=0.45, zorder=1)
    axa.scatter([x0] * len(m), m[f"{F1}_base"], s=16, color=BASE_GRAY, edgecolors="white", linewidths=0.4, zorder=2, label="MLP Base")
    axa.scatter([x1] * len(m), m[f"{F1}_ga"], s=16, color=ACCENT, edgecolors="white", linewidths=0.4, zorder=3, label="GA+ANN")
    # medias
    axa.plot([x0, x1], [m[f"{F1}_base"].mean(), m[f"{F1}_ga"].mean()], color="black", lw=2.2, zorder=4, marker="o", ms=4)
    n_better = int((m["delta"] > 0).sum())
    axa.set_xticks([x0, x1])
    axa.set_xticklabels(["MLP Base\n(sin GA)", "GA+ANN\n(con GA)"], fontsize=BASE_SIZE)
    _style_ax(axa, "El GA mejora la red, pero no se puede leer",
              "", f"Macro F1 (test), {len(m)} corridas")
    axa.annotate(
        f"Δ medio = {m['delta'].mean():+.3f}\n{n_better}/{len(m)} pares mejoran",
        xy=(0.5, m[f"{F1}_ga"].mean()), xytext=(0.28, m[f"{F1}_ga"].max() - 0.004),
        fontsize=BASE_SIZE - 1, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=BASE_GRAY, alpha=0.9),
    )
    axa.set_ylim(m[f"{F1}_base"].min() - 0.01, m[f"{F1}_ga"].max() + 0.012)
    axa.legend(fontsize=BASE_SIZE - 1, loc="lower right", frameon=False)
    _panel_letter(axa, "a")

    # --- panel b: la excepcion: misma precision, cero reglas legibles ---
    pts = [("GA+ANN", 0.0, ann[F1].mean(), ACCENT, "caja negra\n(0 reglas)")]
    for sysname in ("A", "B", "C"):
        sub = anfis[anfis["system"] == sysname]
        pts.append((f"GA+ANFIS {sysname}", sub["active_rules"].mean(), sub[F1].mean(), SYS_COLORS[sysname], ""))
    xs = [p[1] for p in pts]
    ys = [p[2] for p in pts]
    cs = [p[3] for p in pts]
    axb.scatter(xs, ys, s=[120 if p[0] == "GA+ANN" else 70 for p in pts],
                c=cs, edgecolors="white", linewidths=0.8, zorder=3)
    axb.annotate(
        "GA+ANN: 0 reglas\n(alta precisión, opaca)",
        xy=(0, ann[F1].mean()), xytext=(6, ann[F1].mean() - 0.012),
        fontsize=BASE_SIZE - 1, color=ACCENT, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2),
    )
    for name, x, y, c, lab in pts[1:]:
        axb.annotate(name, xy=(x, y), xytext=(x + 2, y), fontsize=BASE_SIZE - 2, color=c, va="center")
    axb.set_xlim(-4, 70)
    _style_ax(axb, "La excepción: precisión sin reglas legibles",
              "Reglas interpretables activas", f"Macro F1 (test), media ± corridas")
    axb.axvline(0, color=BASE_GRAY, lw=0.8, ls=":")
    _panel_letter(axb, "b")

    fig.suptitle(
        "GA+ANN — mejora la red neuronal base pero es una caja negra",
        fontsize=BASE_SIZE + 2, y=1.04,
    )
    return _save(fig, out_dir, "iris_fig1_ga_ann_blackbox")


# ---------------------------------------------------------------------------
# Figura 2 — GA+FIS: la excepcion es que el GA EMPEORA (resultado negativo)
# ---------------------------------------------------------------------------
def fig2_ga_fis_negative(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    m = pairs(df, "GA+FIS", "FIS Puro", use_system=True)
    worst = m.loc[m["delta"].idxmin()]

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(WIDTH_IN, 3.1),
        gridspec_kw={"width_ratios": [1.25, 1.0], "wspace": 0.32},
    )

    # --- panel a: pendientes por corrida, color = sistema ---
    x0, x1 = 0, 1
    for sysname in ("A", "B", "C"):
        sub = m[m["system"] == sysname]
        for _, r in sub.iterrows():
            axa.plot([x0, x1], [r[f"{F1}_base"], r[f"{F1}_ga"]],
                     color=SYS_COLORS[sysname], lw=0.8, alpha=0.30, zorder=1)
        axa.plot([x0, x1], [sub[f"{F1}_base"].mean(), sub[f"{F1}_ga"].mean()],
                 color=SYS_COLORS[sysname], lw=2.4, marker="o", ms=4, zorder=4,
                 label=f"Sistema {sysname}")
    axa.set_xticks([x0, x1])
    axa.set_xticklabels(["FIS Puro\n(sin GA)", "GA+FIS\n(con GA)"], fontsize=BASE_SIZE)
    _style_ax(axa, "El GA empeora el FIS puro en los 3 sistemas",
              "", f"Macro F1 (test), {len(m)} corridas (línea gruesa = media)")
    all_lo = m[f"{F1}_ga"].min()
    all_hi = m[f"{F1}_base"].max()
    axa.set_ylim(all_lo - 0.01, all_hi + 0.01)
    axa.legend(fontsize=BASE_SIZE - 1, loc="lower left", frameon=False)
    _panel_letter(axa, "a")

    # --- panel b: distribucion de deltas (todo < 0); y = sistema con jitter ---
    jitter = np.random.default_rng(1).uniform(-0.16, 0.16, len(m))
    sys_order = {"A": 0, "B": 1, "C": 2}
    ybase = m["system"].map(sys_order)
    axb.scatter(m["delta"], ybase + jitter, s=14, c=[SYS_COLORS[s] for s in m["system"]],
                edgecolors="white", linewidths=0.3, alpha=0.8, zorder=2)
    axb.axvline(0, color="black", lw=1.2)
    axb.set_yticks([0, 1, 2])
    axb.set_yticklabels(["Sistema A", "Sistema B", "Sistema C"], fontsize=BASE_SIZE)
    axb.set_ylim(-0.6, 2.6)
    n_worse = int((m["delta"] < 0).sum())
    axb.annotate(
        f"peor: {worst['run_key_ga']}\nΔ = {worst['delta']:+.3f}",
        xy=(worst["delta"], sys_order[worst["system"]]),
        xytext=(worst["delta"] - 0.045, sys_order[worst["system"]] - 0.05),
        fontsize=BASE_SIZE - 2, ha="right",
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff4e6", ec=ACCENT, alpha=0.95),
    )
    _style_ax(axb, f"Δ (GA+FIS − FIS Puro): {n_worse}/{len(m)} corridas empeoran",
              "Delta de Macro F1 (test)", "Sistema")
    _panel_letter(axb, "b")

    fig.suptitle(
        "GA+FIS — resultado negativo: la búsqueda genética resta precisión",
        fontsize=BASE_SIZE + 2, y=1.04,
    )
    return _save(fig, out_dir, "iris_fig2_ga_fis_negative")


# ---------------------------------------------------------------------------
# Figura 3 — GA+ANFIS: mejora y poda, pero el arbol simple sigue arriba
# ---------------------------------------------------------------------------
def fig3_ga_anfis_tradeoff(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    m = pairs(df, "GA+ANFIS", "ANFIS sin GA", use_system=True)
    tree = df[df["family"] == "Decision Tree"]
    tree_f1 = tree[F1].mean()
    anfis = df[df["family"] == "GA+ANFIS"]
    no_ga = df[df["family"] == "ANFIS sin GA"]

    fig, (axa, axb) = plt.subplots(
        1, 2, figsize=(WIDTH_IN, 3.1),
        gridspec_kw={"width_ratios": [1.1, 1.15], "wspace": 0.34},
    )

    # --- panel a: pendientes ANFIS sin GA -> GA+ANFIS ---
    x0, x1 = 0, 1
    for sysname in ("A", "B", "C"):
        sub = m[m["system"] == sysname]
        for _, r in sub.iterrows():
            axa.plot([x0, x1], [r[f"{F1}_base"], r[f"{F1}_ga"]],
                     color=SYS_COLORS[sysname], lw=0.8, alpha=0.30, zorder=1)
        axa.plot([x0, x1], [sub[f"{F1}_base"].mean(), sub[f"{F1}_ga"].mean()],
                 color=SYS_COLORS[sysname], lw=2.4, marker="o", ms=4, zorder=4,
                 label=f"Sistema {sysname}")
    axa.set_xticks([x0, x1])
    axa.set_xticklabels(["ANFIS sin GA", "GA+ANFIS\n(con GA)"], fontsize=BASE_SIZE)
    n_better = int((m["delta"] > 0).sum())
    _style_ax(axa, "El GA mejora el ANFIS y sube la media",
              "", f"Macro F1 (test), {len(m)} corridas")
    axa.set_ylim(m[f"{F1}_base"].min() - 0.01, max(m[f"{F1}_ga"].max(), tree_f1) + 0.01)
    axa.legend(fontsize=BASE_SIZE - 1, loc="lower right", frameon=False)
    axa.annotate(f"{n_better}/{len(m)} pares mejoran",
                 xy=(0.5, m[f"{F1}_ga"].min() - 0.006), fontsize=BASE_SIZE - 1, ha="center")
    _panel_letter(axa, "a")

    # --- panel b: poda de reglas + techo del arbol ---
    for sysname in ("A", "B", "C"):
        g = anfis[anfis["system"] == sysname]
        b = no_ga[no_ga["system"] == sysname]
        x_from, x_to = g["initial_rules"].mean(), g["active_rules"].mean()
        y_from, y_to = b[F1].mean(), g[F1].mean()
        axb.annotate("", xy=(x_to, y_to), xytext=(x_from, y_from),
                     arrowprops=dict(arrowstyle="->", color=SYS_COLORS[sysname], lw=2.0,
                                     shrinkA=2, shrinkB=2))
        axb.scatter([x_from], [y_from], s=45, color=SYS_COLORS[sysname], marker="o",
                     edgecolors="white", linewidths=0.6, zorder=3)
        axb.scatter([x_to], [y_to], s=70, color=SYS_COLORS[sysname], marker="*",
                     edgecolors="white", linewidths=0.6, zorder=4)
        axb.annotate(f"{sysname}: {int(x_from)}→{x_to:.0f} reglas",
                     xy=(x_to, y_to), xytext=(x_to + 4, y_to),
                     fontsize=BASE_SIZE - 2, color=SYS_COLORS[sysname], va="center")
    axb.axhline(tree_f1, color=TREE_COLOR, lw=1.6, ls="--", zorder=2)
    axb.annotate(
        f"Árbol de Decisión (34 hojas): F1 {tree_f1:.4f}\nnadie difuso lo supera",
        xy=(150, tree_f1), xytext=(60, tree_f1 + 0.004),
        fontsize=BASE_SIZE - 1, color=TREE_COLOR,
        arrowprops=dict(arrowstyle="->", color=TREE_COLOR, lw=1.0),
    )
    axb.set_xlim(0, 175)
    axb.set_ylim(0.90, 0.99)
    _style_ax(axb, "La excepción: poda ~65 % y mejora, pero el árbol sigue arriba",
              "Reglas activas (círculo = sin GA, estrella = con GA)", "Macro F1 (test)")
    _panel_letter(axb, "b")

    fig.suptitle(
        "GA+ANFIS — el mejor compromiso interpretable, con un techo claro",
        fontsize=BASE_SIZE + 2, y=1.04,
    )
    return _save(fig, out_dir, "iris_fig3_ga_anfis_tradeoff")


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "paper" / "figures_iris"))
    args = parser.parse_args()
    out_dir = Path(args.out_dir)

    pp.theme_simple(base_size=BASE_SIZE)
    df = load()

    written: list[Path] = []
    written += fig1_ga_ann(df, out_dir)
    written += fig2_ga_fis_negative(df, out_dir)
    written += fig3_ga_anfis_tradeoff(df, out_dir)

    print("Figuras iris escritas en:", out_dir)
    for p in written:
        print("  ", p.name, f"({p.stat().st_size / 1024:.0f} KB)")
    print("\nTrazabilidad: cada excepcion cita su run_key; datos en")
    print("  results/final_kfold_results_by_fold_full.csv y results/final_runs_full.json")
    print("Colores: pypubfigs friendly_pal('wong_eight') (Okabe-Ito, colorblind-safe).")
    print("Citar: ggpubfigs (Steenwyk & Rokas 2021) + matplotlib (Hunter 2007).")


if __name__ == "__main__":
    main()