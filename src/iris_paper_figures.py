#!/usr/bin/env python3
"""Independent Iris-style publication figures (Gruvbox on white) for the NFC paper.

Reads only the experimental artifacts in ``results/`` and writes a new figure
series to ``paper/iris_figures/`` (or ``--output-dir``). It never touches
``src/paper_figures.py``, ``paper/figures/`` or ``paper/tables/``.

Design follows the Iris skill set: iris (semantics, typography), figure-series
(shared contract: colour + marker + line/hatch + order + exact labels),
compose-figure (drawn at final 178 mm double-column width), show-individuals
(one mark per block where traceability matters), graphical-abstract (honest
headline values), review-figure / colorblind-friendly (grayscale and CVD
proofs, see docs/iris_figure_review.md) and journal-ready (vector + 300 dpi).

Outputs (13 figures x pdf/svg/png = 39 files):
  * 8 main figures: iris_fig01 ... iris_fig08
  * 3 rigour figures: iris_rigor01 ... iris_rigor03
  * 2 conceptual figures: iris_concept01_architecture, iris_concept02_graphical_abstract

Usage:
    uv run python src/iris_paper_figures.py --tag full
    uv run python src/iris_paper_figures.py --tag standard --output-dir /tmp/opencode/iris_preview
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, LogNorm, to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = ROOT / "paper" / "iris_figures"

# ---------------------------------------------------------------------------
# Locked Gruvbox palette (white background; dark variants for marks, ink text)
# ---------------------------------------------------------------------------
WHITE = "#FFFFFF"
INK = "#282828"
INK2 = "#3C3836"
MUTED = "#665C54"
FAINT = "#7C6F64"
GRID = "#D5C4A1"
GRID_L = "#E5E5E5"

SYSTEM_COLOR = {"A": "#458588", "B": "#B16286", "C": "#CC241D"}
SYSTEM_HATCH = {"A": "///", "B": "\\\\", "C": "xx"}
SYSTEM_LS = {"A": "-", "B": "--", "C": ":"}

# marker shape / line style = method family; fill vs open = GA vs no GA
FAMILY_STYLE = {
    "Decision Tree": dict(marker="v", ls=":", filled=True, color=INK2, hatch="oo"),
    "MLP Base": dict(marker="o", ls="--", filled=True, color=MUTED, hatch="--"),
    "GA+ANN": dict(marker="P", ls="-.", filled=True, color="#D65D0E", hatch=".."),
    "FIS Puro": dict(marker="o", ls=":", filled=False, hatch="||"),
    "ANFIS sin GA": dict(marker="s", ls="--", filled=False, hatch="\\\\"),
    "GA+FIS": dict(marker="^", ls="-.", filled=True, hatch="xx"),
    "GA+ANFIS": dict(marker="D", ls="-", filled=True, hatch="///"),
}
AUX_STYLE = {
    "Random Forest": dict(marker="X", ls="-", filled=True, color="#504945", hatch="++"),
}

# Evaluation catalog (exact display order used in every figure)
MODEL_ORDER = [
    ("Random Forest", ""),
    ("Decision Tree", ""),
    ("MLP Base", ""),
    ("GA+ANN", ""),
    ("FIS Puro", "A"), ("FIS Puro", "B"), ("FIS Puro", "C"),
    ("GA+FIS", "A"), ("GA+FIS", "B"), ("GA+FIS", "C"),
    ("ANFIS sin GA", "A"), ("ANFIS sin GA", "B"), ("ANFIS sin GA", "C"),
    ("GA+ANFIS", "A"), ("GA+ANFIS", "B"), ("GA+ANFIS", "C"),
]

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_UNITS = {"N": "kg/ha", "P": "kg/ha", "K": "kg/ha",
                 "temperature": "°C", "humidity": "%", "ph": "pH", "rainfall": "mm"}
FEATURE_LABELS = {
    "N": "N (kg/ha)", "P": "P (kg/ha)", "K": "K (kg/ha)",
    "temperature": "Temperatura (°C)", "humidity": "Humedad (%)",
    "ph": "pH", "rainfall": "Lluvia (mm)",
}
# Physical universes copied from src/data_loader.py (read-only reference)
UNIVERSES = {
    "N": (0.0, 140.0), "P": (5.0, 145.0), "K": (5.0, 205.0),
    "temperature": (8.0, 45.0), "humidity": (14.0, 100.0),
    "ph": (3.5, 10.0), "rainfall": (20.0, 300.0),
}

WEIGHT_CODE = {
    "0.90/0.05/0.05": "W1",
    "0.75/0.15/0.10": "W2",
    "0.60/0.25/0.15": "W3",
    "0.50/0.35/0.15": "W4",
}
WEIGHT_LEGEND = [
    ("W1", "0.90/0.05/0.05"), ("W2", "0.75/0.15/0.10"),
    ("W3", "0.60/0.25/0.15"), ("W4", "0.50/0.35/0.15"),
]
CATEGORY_STYLE = {
    "Crítica": dict(color="#CC241D", hatch="///"),
    "Moderada": dict(color="#D65D0E", hatch="..."),
    "Marginal/Redundante": dict(color=FAINT, hatch="xx"),
}


# ---------------------------------------------------------------------------
# Style and IO helpers
# ---------------------------------------------------------------------------
def configure_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.5,
        "axes.titlesize": 8.0,
        "axes.labelsize": 8.0,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "legend.fontsize": 6.8,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK2,
        "text.color": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.linewidth": 0.7,
        "xtick.major.width": 0.7,
        "ytick.major.width": 0.7,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "axes.grid": False,
        "grid.color": GRID,
        "grid.linewidth": 0.55,
        "grid.alpha": 0.75,
        "hatch.linewidth": 0.55,
        "figure.facecolor": WHITE,
        "axes.facecolor": WHITE,
        "savefig.facecolor": WHITE,
        "savefig.edgecolor": WHITE,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def tint(color: str, white_fraction: float = 0.6) -> Tuple[float, float, float]:
    """Blend a Gruvbox colour toward white (keeps fills light, hatches legible)."""
    r, g, b = to_rgb(color)
    return (r + (1 - r) * white_fraction,
            g + (1 - g) * white_fraction,
            b + (1 - b) * white_fraction)


def _relative_luminance(rgb: Sequence[float]) -> float:
    vals = []
    for c in rgb[:3]:
        vals.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    return 0.2126 * vals[0] + 0.7152 * vals[1] + 0.0722 * vals[2]


def readable_text_on(color) -> str:
    bg = to_rgb(color)
    lb = _relative_luminance(bg)
    lw = 1.0
    li = _relative_luminance(to_rgb(INK2))
    c_white = (max(lb, lw) + 0.05) / (min(lb, lw) + 0.05)
    c_ink = (max(lb, li) + 0.05) / (min(lb, li) + 0.05)
    return WHITE if c_white >= c_ink else INK2


def style_of(family: str, system: Optional[str] = None) -> Dict[str, object]:
    base = dict(AUX_STYLE.get(family, FAMILY_STYLE.get(family, FAMILY_STYLE["GA+ANFIS"])))
    sys_key = "" if system is None or (isinstance(system, float) and math.isnan(system)) else str(system)
    if sys_key in SYSTEM_COLOR:
        base["color"] = SYSTEM_COLOR[sys_key]
    base["system"] = sys_key
    base["facecolor"] = base["color"] if base.get("filled", True) else WHITE
    base["edgecolor"] = INK if base.get("filled", True) else base["color"]
    return base


def model_label(family: str, system: Optional[str] = None) -> str:
    s = "" if system is None or (isinstance(system, float) and math.isnan(system)) else str(system)
    return f"{family} {s}".strip()


def canonical_model(family: str, system: str) -> str:
    return model_label(family, system)


def format_p(p: float) -> str:
    if not np.isfinite(p):
        return "p=n.d."
    if p == 0.0:
        return r"$p<10^{-300}$"
    if p < 1e-3:
        exp = math.floor(math.log10(p))
        mant = p / (10.0 ** exp)
        return rf"$p={mant:.1f}\times 10^{{{exp}}}$"
    return f"p={p:.3f}"


def clean_axes(ax: plt.Axes, grid_axis: str = "x", hide_top_right: bool = True) -> None:
    if hide_top_right:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="major", pad=2.0, length=2.6)
    if grid_axis:
        ax.set_axisbelow(True)
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.55, alpha=0.7)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext, kwargs in (
        ("pdf", {}),
        ("svg", {}),
        ("png", {"dpi": 300}),
    ):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, format=ext, facecolor=WHITE, edgecolor=WHITE,
                    bbox_inches=None, **kwargs)
        paths.append(p)
    plt.close(fig)
    return paths


def _suffix(tag: str) -> str:
    return "_full" if tag == "full" else ("" if tag in ("standard", "") else f"_{tag}")


def resolve_artifact(tag: str, stem: str, ext: str = "csv") -> Path:
    results = ROOT / "results"
    if tag == "full":
        cands = [results / f"{stem}_full.{ext}", results / f"{stem}.{ext}"]
    elif tag in ("standard", ""):
        cands = [results / f"{stem}.{ext}", results / f"{stem}_standard.{ext}"]
    else:
        cands = [results / f"{stem}_{tag}.{ext}", results / f"{stem}.{ext}"]
    for p in cands:
        if p.exists():
            return p
    raise FileNotFoundError(f"Artifact not found for tag={tag!r}: {[str(p) for p in cands]}")


@lru_cache(maxsize=8)
def load_runs(tag: str) -> List[dict]:
    results = ROOT / "results"
    if tag == "full":
        cands = [results / "final_runs_full.json", results / "final_runs.json"]
    elif tag in ("standard", ""):
        cands = [results / "final_runs_final_standard.json", results / "final_runs.json",
                 results / "final_runs_full.json"]
    else:
        cands = [results / f"final_runs_{tag}.json", results / "final_runs.json"]
    for p in cands:
        if p.exists():
            payload = json.loads(p.read_text(encoding="utf-8"))
            runs = payload.get("runs", payload) if isinstance(payload, dict) else payload
            return list(runs)
    raise FileNotFoundError(f"Runs checkpoint not found for tag={tag!r}: {[str(p) for p in cands]}")


def load_kfold(tag: str) -> pd.DataFrame:
    all16_path = ROOT / "results" / f"final_kfold_metrics_all16{_suffix(tag)}.csv"
    if all16_path.exists():
        df = pd.read_csv(all16_path)
    else:
        df = pd.read_csv(resolve_artifact(tag, "final_kfold_results_by_fold"))
    df["family"] = df["family"].astype(str)
    df["sys"] = df["system"].apply(
        lambda v: "" if pd.isna(v) or str(v).strip() in ("", "nan", "None") else str(v).strip()
    )
    df["model"] = [model_label(f, s) for f, s in zip(df["family"], df["sys"])]
    df["seed"] = pd.to_numeric(df["seed"], errors="coerce").astype(int)
    df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype(int)
    # Merge Random Forest supplement (model 16) when available
    rf_path = ROOT / "results" / f"final_rf_kfold{_suffix(tag)}.csv"
    if rf_path.exists() and not (df["family"] == "Random Forest").any():
        rf = pd.read_csv(rf_path)
        rf["family"] = "Random Forest"
        rf["sys"] = ""
        rf["system"] = ""
        rf["model"] = "Random Forest"
        rf["seed"] = pd.to_numeric(rf["seed"], errors="coerce").astype(int)
        rf["fold"] = pd.to_numeric(rf["fold"], errors="coerce").astype(int)
        if "run_key" not in rf.columns:
            rf["run_key"] = [f"Random Forest|seed={s}|fold={f}" for s, f in zip(rf["seed"], rf["fold"])]
        for col in df.columns:
            if col not in rf.columns:
                rf[col] = np.nan
        df = pd.concat([df, rf[df.columns]], ignore_index=True)
    return df


def get_model_values(df: pd.DataFrame, family: str, system: str, column: str) -> pd.DataFrame:
    sub = df[(df["family"] == family) & (df["sys"] == system)]
    return sub[["seed", "fold", column, "run_key"]].sort_values(["seed", "fold"]).reset_index(drop=True)


def find_run(runs: Sequence[dict], family: str, **conds) -> dict:
    for r in runs:
        if r.get("family") == family and all(r.get(k) == v for k, v in conds.items()):
            return r
    raise KeyError(f"Run not found: family={family!r}, {conds}")


def panel_tag(ax: plt.Axes, letter: str, x: float = -0.08, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=9.0, fontweight="bold", color=INK)


def custom_legend_handle(family: str, system: Optional[str] = None, marker_size: float = 5.2) -> Line2D:
    st = style_of(family, system)
    return Line2D([0], [0], linestyle=st["ls"], linewidth=1.3, color=st["color"],
                  marker=st["marker"], markersize=marker_size,
                  markerfacecolor=st["facecolor"], markeredgecolor=st["edgecolor"],
                  markeredgewidth=0.8, label=model_label(family, system or ""))


def patch_handle(label: str, color: str, hatch: str = "", face_alpha: float = 0.6) -> Patch:
    return Patch(facecolor=tint(color, face_alpha), edgecolor=color,
                 linewidth=0.8, hatch=hatch, label=label)


# ---------------------------------------------------------------------------
# Data-driven figures
# ---------------------------------------------------------------------------
PAIRS = [
    ("MLP Base", "", "GA+ANN", ""),
    ("FIS Puro", "A", "GA+FIS", "A"),
    ("FIS Puro", "B", "GA+FIS", "B"),
    ("FIS Puro", "C", "GA+FIS", "C"),
    ("ANFIS sin GA", "A", "GA+ANFIS", "A"),
    ("ANFIS sin GA", "B", "GA+ANFIS", "B"),
    ("ANFIS sin GA", "C", "GA+ANFIS", "C"),
]


def paired_deltas(df: pd.DataFrame, base: Tuple[str, str], ga: Tuple[str, str]) -> pd.DataFrame:
    a = get_model_values(df, base[0], base[1], "test_macro_f1")
    b = get_model_values(df, ga[0], ga[1], "test_macro_f1")
    m = a.merge(b, on=["seed", "fold"], suffixes=("_base", "_ga"))
    m["delta"] = m["test_macro_f1_ga"] - m["test_macro_f1_base"]
    return m


def wilcoxon_p(delta: Sequence[float], use_scientific: bool = False) -> Tuple[str, float]:
    try:
        from scipy.stats import wilcoxon
        d = np.asarray(delta, dtype=float)
        if np.allclose(d, 0):
            return "p=1.00", 1.0
        p = float(wilcoxon(d).pvalue)
        if use_scientific and p < 0.001:
            if p == 0.0:
                return r"$<10^{-300}$", 0.0
            exp = math.floor(math.log10(p))
            mant = p / (10.0 ** exp)
            return rf"${mant:.1f}\times 10^{{{exp}}}$", p
        if p < 0.001:
            return "<0.001", p
        return f"{p:.3f}", p
    except Exception:
        return "n.d.", float("nan")


def fig01_kfold(df: pd.DataFrame, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    present = [(f, s) for f, s in MODEL_ORDER if ((df["family"] == f) & (df["sys"] == s)).any()]
    stacked = width_in <= 5.6
    if stacked:
        fig = plt.figure(figsize=(width_in, 6.2), layout="constrained")
        gs = fig.add_gridspec(2, 1, height_ratios=[1.65, 1.0], hspace=0.22)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[1, 0])
    else:
        fig = plt.figure(figsize=(width_in, 5.7), layout="constrained")
        gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.14)
        ax1 = fig.add_subplot(gs[0, 0])
        ax2 = fig.add_subplot(gs[0, 1])

    rng = np.random.default_rng(20261223)
    n = len(present)
    ys = np.arange(n)[::-1]
    all_vals = []
    for y, (fam, sys) in zip(ys, present):
        vals = get_model_values(df, fam, sys, "test_macro_f1")["test_macro_f1"].to_numpy(float)
        all_vals.extend(vals.tolist())
        st = style_of(fam, sys)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        fc = st["color"] if st["filled"] else WHITE
        ec = "none" if st["filled"] else st["color"]
        ax1.scatter(vals, y + jitter, s=9.5, marker=st["marker"], facecolor=fc,
                    edgecolor=ec, linewidths=0.45, alpha=0.60 if st["filled"] else 0.75,
                    zorder=2)
        mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        ax1.errorbar([mean], [y], xerr=[sd], fmt="none", ecolor=INK2,
                     elinewidth=0.8, capsize=1.8, capthick=0.8, zorder=3)
        ax1.scatter([mean], [y], s=44, marker=st["marker"], facecolor=st["color"],
                    edgecolor=INK, linewidths=0.9, zorder=4)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([model_label(f, s) for f, s in present], fontsize=6.6 if stacked else 6.9)
    ax1.set_ylim(-0.7, n - 0.3)
    xlo = math.floor(min(all_vals) * 50) / 50 - 0.015
    label_x = 1.008
    xhi = 1.080 if stacked else 1.078
    ax1.set_xlim(xlo, xhi)
    ax1.set_xlabel("Macro F1 test · 25 bloques (5 semillas × 5 folds)", fontsize=7.0 if stacked else 7.8)
    clean_axes(ax1, "x")
    # family separators (account for optional Random Forest row at the top)
    n_non_rf = len([p for p in present if p[0] != "Random Forest"])
    for offset in (3, 6, 9, 12):
        if offset < n_non_rf:
            ax1.axhline(offset - 0.5, color=GRID_L, lw=0.8, zorder=0)
    # mean labels in their own column clear of every marker
    for y, (fam, sys) in zip(ys, present):
        vals = get_model_values(df, fam, sys, "test_macro_f1")["test_macro_f1"].to_numpy(float)
        ax1.text(label_x, y, f"{vals.mean():.3f}", ha="left", va="center",
                 fontsize=6.1, color=INK2)
    ax1.text(-0.26 if stacked else -0.34, 1.02, "a", transform=ax1.transAxes, fontsize=9.2,
             fontweight="bold", ha="left", va="bottom")

    # Paired deltas + paired Wilcoxon (raw two-sided p)
    rows = []
    for base, ga in zip([(p[0], p[1]) for p in PAIRS], [(p[2], p[3]) for p in PAIRS]):
        m = paired_deltas(df, base, ga)
        p_str, p_val = wilcoxon_p(m["delta"].to_numpy(), use_scientific=True)
        rows.append((base, ga, m, p_str, p_val))
    n2 = len(rows)
    ys2 = np.arange(n2)[::-1]
    all_d = np.concatenate([r[2]["delta"].to_numpy(float) for r in rows])
    dxlo = min(-0.005, float(all_d.min()) - 0.015)
    dxhi = float(all_d.max()) + (0.068 if stacked else 0.078)
    ax2.axvline(0.0, color=INK2, lw=0.7, zorder=1)
    for y, (base, ga, m, p_str, _p_val) in zip(ys2, rows):
        dvals = m["delta"].to_numpy(float)
        st = style_of(ga[0], ga[1])
        jitter = rng.uniform(-0.18, 0.18, size=len(dvals))
        ax2.scatter(dvals, y + jitter, s=10.5, marker=st["marker"],
                    facecolor=st["facecolor"], edgecolor=st["edgecolor"],
                    linewidths=0.5, alpha=0.62, zorder=2)
        mean = float(np.mean(dvals))
        ax2.scatter([mean], [y], s=44, marker="D", facecolor=st["color"],
                    edgecolor=INK, linewidths=0.9, zorder=4)
        ax2.text(dxhi - 0.004, y, p_str, ha="right", va="center",
                 fontsize=6.1, color=INK2)
    labels = [f"{model_label(*ga)} − {model_label(*base)}" for base, ga, _, _, _ in rows]
    ax2.set_yticks(ys2)
    ax2.set_yticklabels(labels, fontsize=6.4 if stacked else 6.5)
    ax2.set_ylim(-0.7, n2 - 0.3)
    ax2.set_xlim(dxlo, dxhi)
    ax2.set_xlabel("Δ Macro F1 test (GA − base)", fontsize=7.0 if stacked else 7.8)
    clean_axes(ax2, "x")
    ax2.text(1.0, 1.02, "p Wilcoxon (crudo)", transform=ax2.transAxes, ha="right",
             va="bottom", fontsize=6.1, color=INK2)
    ax2.text(-0.26 if stacked else -0.02, 1.02, "b", transform=ax2.transAxes, fontsize=9.2,
             fontweight="bold", ha="left", va="bottom")
    return save_figure(fig, out_dir, "iris_fig01_kfold_macro_f1")


def fig02_pareto(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    pf = pd.read_csv(resolve_artifact(tag, "final_pareto_front"))
    height = 3.65 * (width_in / 7.1)
    figure = plt.figure(figsize=(width_in, height), layout="constrained")
    gs = figure.add_gridspec(1, 2, width_ratios=[3.15, 1.05], wspace=0.04)
    ax = figure.add_subplot(gs[0, 0])
    lax = figure.add_subplot(gs[0, 1])
    lax.axis("off")

    pf["weight_code"] = pf["weights"].map(WEIGHT_CODE)
    pf["is_pareto"] = pf["pareto_optimal"].astype(str).str.lower().eq("true")
    # y=x reference
    lo = min(pf["val_macro_f1"].min(), pf["test_macro_f1"].min()) - 0.006
    hi = max(pf["val_macro_f1"].max(), pf["test_macro_f1"].max()) + 0.006
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=0)
    ax.text(hi - 0.002, hi - 0.004, "y = x", color=MUTED, fontsize=6.5,
            ha="right", va="top")

    offsets = {
        ("A", "W1"): (6, 6), ("A", "W2"): (-32, 5), ("A", "W3"): (8, 5), ("A", "W4"): (-34, 8),
        ("B", "W1"): (7, 3), ("B", "W2"): (7, -11), ("B", "W3"): (2, -13), ("B", "W4"): (-10, 10),
        ("C", "W1"): (7, 4), ("C", "W2"): (7, -9), ("C", "W3"): (6, 7), ("C", "W4"): (-34, 7),
    }
    for sys, d in pf.groupby("system", sort=True):
        order = [WEIGHT_CODE[w] for w in ["0.90/0.05/0.05", "0.75/0.15/0.10",
                                          "0.60/0.25/0.15", "0.50/0.35/0.15"] if w in set(d["weights"])]
        d = d.set_index("weight_code").loc[[o for o in order if o in set(d["weight_code"])]].reset_index()
        color = SYSTEM_COLOR.get(sys, INK2)
        ls = SYSTEM_LS.get(sys, "-")
        ax.plot(d["val_macro_f1"], d["test_macro_f1"], color=color, ls=ls, lw=1.25,
                zorder=1, alpha=0.9)
        for _, row in d.iterrows():
            pareto = bool(row["is_pareto"])
            ax.scatter([row["val_macro_f1"]], [row["test_macro_f1"]],
                       s=76 if pareto else 42, marker="D",
                       facecolor=color, edgecolor=INK if pareto else color,
                       linewidths=1.2 if pareto else 0.6, alpha=1.0 if pareto else 0.72,
                       zorder=4 if pareto else 3)
            off = offsets.get((sys, row["weight_code"]), (5, 5))
            r_act = int(row["active_rules"]) if "active_rules" in row and pd.notna(row["active_rules"]) else None
            lbl = f"{row['weight_code']} ({r_act}r)" if r_act is not None else row["weight_code"]
            ax.annotate(lbl, (row["val_macro_f1"], row["test_macro_f1"]),
                        xytext=off, textcoords="offset points", fontsize=5.3 if width_in < 5.6 else 5.6,
                        color=INK2, ha="left", va="center", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.07", fc=WHITE, ec="none", alpha=0.88))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Macro F1 validación")
    ax.set_ylabel("Macro F1 test")
    clean_axes(ax, "both")
    ax.xaxis.set_major_locator(MultipleLocator(0.005))
    ax.yaxis.set_major_locator(MultipleLocator(0.005))
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(6.4)
    # compact annotation
    ax.text(0.015, 0.025, "Pareto en (F1 val, reglas, params TP)\nseed=10, fold=1 · 12 runs (n=1)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=5.9 if width_in < 5.6 else 6.2,
            color=INK2, bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=GRID, lw=0.6))

    # legend panel
    handles = []
    for sys in ["A", "B", "C"]:
        handles.append(Line2D([0], [0], color=SYSTEM_COLOR[sys], ls=SYSTEM_LS[sys], lw=1.3,
                              marker="D", markersize=5.0, markerfacecolor=SYSTEM_COLOR[sys],
                              markeredgecolor=INK, label=f"Sistema {sys}"))
    handles.append(Line2D([0], [0], ls="none", marker="D", markersize=6.2,
                          markerfacecolor=tint(MUTED, 0.35), markeredgecolor=INK,
                          markeredgewidth=1.2, label="Pareto-óptimo"))
    handles.append(Line2D([0], [0], ls="none", marker="D", markersize=4.4,
                          markerfacecolor=tint(MUTED, 0.65), markeredgecolor=MUTED,
                          markeredgewidth=0.6, label="No Pareto-óptimo"))
    lax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.96),
               frameon=False, handlelength=1.6, borderaxespad=0.0, labelspacing=0.45,
               fontsize=6.1 if width_in < 5.6 else 6.6)
    lax.text(0.0, 0.36, "Pesos (w1 F1 val /\nw2 reglas / w3 params)", fontsize=6.0 if width_in < 5.6 else 6.5,
             fontweight="bold", color=INK2, transform=lax.transAxes, va="top", linespacing=1.18)
    for i, (code, w) in enumerate(WEIGHT_LEGEND):
        lax.text(0.0, 0.225 - i * 0.068, f"{code}  {w}", fontsize=5.9 if width_in < 5.6 else 6.3,
                 color=INK2, transform=lax.transAxes, va="top", family="DejaVu Sans")
    return save_figure(figure, out_dir, "iris_fig02_pareto_frontera")


def fig03_coverage(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    runs = load_runs(tag)
    cov = find_run(runs, "Coverage Ablation")
    crops = sorted(pd.read_csv(resolve_artifact(tag, "final_class_coverage_report"))["crop"].unique().tolist())
    before = np.asarray(cov["f1_before"], dtype=float)
    after = np.asarray(cov["f1_after"], dtype=float)
    active_before = np.asarray(cov["active_before"], dtype=int)
    active_after = np.asarray(cov["active_after"], dtype=int)
    if len(crops) != len(before):
        raise ValueError("Coverage crop list and run vectors differ in length")
    order = np.argsort(before)
    height = 5.5 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    ax = fig.add_subplot(111)
    ys = np.arange(len(order))
    before_ord, after_ord = before[order], after[order]
    crops_ord = [crops[i] for i in order]
    active_ord = active_before[order]
    active_after_ord = active_after[order]

    for y, b, a, act in zip(ys, before_ord, after_ord, active_ord):
        recovered = act == 0
        line_color = "#D65D0E" if recovered else GRID
        lw = 1.5 if recovered else 1.0
        ax.plot([b, a], [y, y], color=line_color, lw=lw, zorder=1, solid_capstyle="round")
        ax.scatter([b], [y], s=42 if recovered else 34, marker="o", facecolor=WHITE,
                   edgecolor="#D65D0E" if recovered else FAINT,
                   linewidths=1.5 if recovered else 1.0, zorder=5 if recovered else 3)
        ax.scatter([a], [y], s=32, marker="s",
                   facecolor=SYSTEM_COLOR["B"], edgecolor=INK if recovered else SYSTEM_COLOR["B"],
                   linewidths=0.85, zorder=4)

    labels = [f"{c}*" if act == 0 else c for c, act in zip(crops_ord, active_ord)]
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=7.0)
    for tick, act in zip(ax.get_yticklabels(), active_ord):
        if act == 0:
            tick.set_fontweight("bold")
            tick.set_color(INK)
    ax.set_ylim(-0.7, len(order) - 0.3)
    ax.set_xlim(0.70, 1.085)
    ax.set_xlabel("F1 test por cultivo")
    clean_axes(ax, "x")
    ax.xaxis.set_major_locator(MultipleLocator(0.05))

    # annotate recovered rows with rule reactivation counts
    for y, _c, b, a, act_b, act_a in zip(ys, crops_ord, before_ord, after_ord, active_ord, active_after_ord):
        if act_b == 0:
            if abs(a - b) > 1e-6:
                txt = f"{b:.3f}→{a:.3f} (0→{act_a}r)"
            else:
                txt = f"0→{act_a} regla"
            ax.text(max(a, b) + 0.008, y, txt, va="center", ha="left",
                    fontsize=5.9, color=INK2)

    # summary box in the empty upper-left area
    msg = (f"Macro F1 (22 cultivos): {cov['macro_f1_before']:.4f} → {cov['macro_f1_after']:.4f} "
           f"(+{cov['macro_f1_after'] - cov['macro_f1_before']:.4f})\n"
           f"Cultivos sin reglas activas: {cov['uncovered_before']} → {cov['uncovered_after']} · "
           f"Avance 2 (seed={cov['seed']}, partición fija)")
    ax.text(0.012, 0.985, msg, transform=ax.transAxes, ha="left", va="top",
            fontsize=6.3, color=INK2,
            bbox=dict(boxstyle="round,pad=0.3", fc=WHITE, ec=GRID, lw=0.6))

    legend_handles = [
        Line2D([0], [0], ls="none", marker="o", markersize=5, markerfacecolor=WHITE,
               markeredgecolor=FAINT, markeredgewidth=1.0, label="Antes · GA+ANFIS B (sin rep.)"),
        Line2D([0], [0], ls="none", marker="s", markersize=5,
               markerfacecolor=SYSTEM_COLOR["B"], markeredgecolor=SYSTEM_COLOR["B"],
               label="Después · reparación de cobertura"),
        Line2D([0], [0], ls="none", marker="o", markersize=5, markerfacecolor=WHITE,
               markeredgecolor="#D65D0E", markeredgewidth=1.4,
               label="* 0 reglas antes (recuperado)"),
    ]
    ax.legend(handles=legend_handles, loc="lower left", bbox_to_anchor=(0.0, 1.01, 1.0, 0.1),
              mode="expand", ncol=3, frameon=False, borderaxespad=0.0,
              handletextpad=0.4, columnspacing=1.2)
    return save_figure(fig, out_dir, "iris_fig03_cobertura")


def fig04_pruning_grid(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    runs = load_runs(tag)
    ra = find_run(runs, "Rule Ablation")
    grids = ra["pruning_grids"]
    crops = sorted(pd.read_csv(resolve_artifact(tag, "final_class_coverage_report"))["crop"].unique().tolist())
    systems = [s for s in ["A", "B", "C"] if s in grids]
    height = 5.9 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    widths = [1.0 if grids[s]["num_terms"] == 3 else (1.0 + 0.33 * (grids[s]["num_terms"] - 3)) for s in systems]
    gs = fig.add_gridspec(1, len(systems), width_ratios=widths, wspace=0.08)
    axes = []
    for i, sys in enumerate(systems):
        ax = fig.add_subplot(gs[0, i])
        axes.append(ax)
        info = grids[sys]
        k = int(info["num_terms"])
        mask = np.asarray(info["mask"], dtype=int)
        active = int(np.sum(mask))
        total = len(mask)
        color = SYSTEM_COLOR[sys]
        hatch = SYSTEM_HATCH[sys]
        # mask is crop-major: 22 crops x K terms
        m = mask.reshape(len(crops), k)
        for r in range(len(crops)):
            y = len(crops) - 1 - r
            for t in range(k):
                on = bool(m[r, t])
                fc = tint(color, 0.52) if on else WHITE
                ec = color if on else "#CFC3B0"
                rect = Rectangle((t, y), 1.0, 1.0, facecolor=fc, edgecolor=ec,
                                 linewidth=0.65 if on else 0.4,
                                 hatch=hatch if on else None, zorder=2)
                ax.add_patch(rect)
        ax.set_xlim(0, k)
        ax.set_ylim(0, len(crops))
        ax.set_xticks(np.arange(k) + 0.5)
        ax.set_xticklabels([str(t + 1) for t in range(k)], fontsize=6.5)
        ax.set_yticks(np.arange(len(crops)) + 0.5)
        if i == 0:
            ax.set_yticklabels(list(reversed(crops)), fontsize=6.6)
            ax.set_ylabel("Cultivo")
        else:
            ax.set_yticklabels([])
        ax.tick_params(length=0, pad=1.6)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ret = 100.0 * active / total
        ref_meta = {"A": "s=50, f=4", "B": "s=30, f=4", "C": "s=40, f=5"}.get(sys, "n=1")
        ax.set_title(f"Sistema {sys} · K={k} (n=1: {ref_meta})\n{active}/{total} activas ({ret:.0f} %)",
                     fontsize=7.2, pad=3, linespacing=1.15)
        ax.set_xlabel("Término t = (R mod K) + 1", fontsize=7.0)
    legend_handles = [
        patch_handle(f"Activa · Sistema {sys}", SYSTEM_COLOR[sys], SYSTEM_HATCH[sys], 0.52)
        for sys in systems
    ] + [Patch(facecolor=WHITE, edgecolor="#CFC3B0", linewidth=0.6, hatch="", label="Podada")]
    fig.legend(handles=legend_handles, loc="outside lower center", ncol=4,
               frameon=False, handlelength=1.8, columnspacing=1.4,
               handletextpad=0.5, borderaxespad=0.2)
    return save_figure(fig, out_dir, "iris_fig04_poda_reglas")


def fig05_rule_ablation(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    ra = pd.read_csv(resolve_artifact(tag, "final_rule_ablation_report"))
    systems = [s for s in ["A", "B", "C"] if s in set(ra["system"])]
    selected = []
    for sys in systems:
        d = ra[ra["system"] == sys]
        for cat, k in (("Crítica", 3), ("Moderada", 2), ("Marginal/Redundante", 2)):
            sub = d[d["impact_category"] == cat].sort_values("delta_f1", ascending=False).head(k)
            selected.append(sub)
    sel = pd.concat(selected, ignore_index=True)
    max_delta = float(sel["delta_f1"].max()) if len(sel) else 1.0

    height = 6.1 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height))
    if width_in < 5.6:
        fig.subplots_adjust(left=0.34, right=0.97, top=0.88, bottom=0.10, hspace=0.30)
    else:
        fig.subplots_adjust(left=0.25, right=0.97, top=0.89, bottom=0.09, hspace=0.28)
    gs = fig.add_gridspec(len(systems), 1, hspace=0.30 if width_in < 5.6 else 0.28)
    axes = []
    for i, sys in enumerate(systems):
        ax = fig.add_subplot(gs[i, 0], sharex=axes[0] if axes else None)
        axes.append(ax)
        d = sel[sel["system"] == sys].sort_values("delta_f1", ascending=True).reset_index(drop=True)
        # ascending order so the largest delta is at the top of horizontal plot
        ys = np.arange(len(d))
        for y, (_, row) in zip(ys, d.iterrows()):
            cstyle = CATEGORY_STYLE.get(row["impact_category"], dict(color=FAINT, hatch=""))
            ax.barh(y, row["delta_f1"], height=0.66,
                    facecolor=tint(cstyle["color"], 0.58), edgecolor=cstyle["color"],
                    hatch=cstyle["hatch"], linewidth=0.8, zorder=3)
            ax.text(row["delta_f1"] + 0.0025, y, f"{row['delta_f1']:.3f}",
                    va="center", ha="left", fontsize=6.2, color=INK2)
        k_val = {"A": 3, "B": 5, "C": 7}.get(sys, 1)
        ax.set_yticks(ys)
        ax.set_yticklabels(
            [f"{r['crop']} · t={(int(r['rule_id']) % k_val) + 1} (R#{int(r['rule_id'])})" for _, r in d.iterrows()],
            fontsize=6.3 if width_in < 5.6 else 6.6,
        )
        ax.set_ylim(-0.6, len(d) - 0.4)
        ax.set_xlim(0, max_delta * 1.18)
        clean_axes(ax, "x")
        ax.grid(False)
        ax.grid(True, axis="x", color=GRID, linewidth=0.55, alpha=0.7)
        if i < len(systems) - 1:
            ax.tick_params(labelbottom=False)
        ref_meta = {"A": "seed=50, fold=4", "B": "seed=30, fold=4", "C": "seed=40, fold=5"}.get(sys, "n=1")
        ax.set_title(f"Sistema {sys} · {len(ra[ra['system'] == sys])} reglas ({ref_meta}, top 3/2/2)",
                     loc="left", fontsize=7.0 if width_in < 5.6 else 7.6, pad=3)
        if i == len(systems) - 1:
            ax.set_xlabel("Δ F1 validación al retirar la regla (leave-one-rule-out)")
    handles = [
        patch_handle("Crítica", CATEGORY_STYLE["Crítica"]["color"],
                     CATEGORY_STYLE["Crítica"]["hatch"], 0.58),
        patch_handle("Moderada", CATEGORY_STYLE["Moderada"]["color"],
                     CATEGORY_STYLE["Moderada"]["hatch"], 0.58),
        patch_handle("Marginal / Redundante", CATEGORY_STYLE["Marginal/Redundante"]["color"],
                     CATEGORY_STYLE["Marginal/Redundante"]["hatch"], 0.58),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.56, 0.995),
               ncol=3, frameon=False,
               handlelength=1.9, columnspacing=1.6, handletextpad=0.5,
               title="Categoría de impacto", title_fontsize=7.0)
    return save_figure(fig, out_dir, "iris_fig05_ablacion_reglas")


def fig06_mfs(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    runs = load_runs(tag)
    ra = find_run(runs, "Rule Ablation")
    mfs = ra["mfs_comparison"]
    systems = [s for s in ["A", "B", "C"] if s in mfs]
    features = list(FEATURE_COLS)
    nf = len(features)
    height = 4.45 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    gs = fig.add_gridspec(1, len(systems), wspace=0.06)
    axes = []
    for i, sys in enumerate(systems):
        ax = fig.add_subplot(gs[0, i], sharey=axes[0] if axes else None)
        axes.append(ax)
        info = mfs[sys]
        k = int(info["num_terms"])
        ic = np.asarray(info["init_centers"], dtype=float)
        isig = np.asarray(info["init_sigmas"], dtype=float)
        oc = np.asarray(info["opt_centers"], dtype=float)
        osig = np.asarray(info["opt_sigmas"], dtype=float)
        lo = np.array([UNIVERSES[f][0] for f in features], dtype=float)[:, None]
        hi = np.array([UNIVERSES[f][1] for f in features], dtype=float)[:, None]
        span = hi - lo
        ic_n, isig_n = (ic - lo) / span, isig / span
        oc_n, osig_n = (oc - lo) / span, osig / span
        color = SYSTEM_COLOR[sys]
        ypos = np.arange(nf)[::-1].astype(float)
        for r in range(nf):
            y = ypos[r]
            # optimized centers +- sigma with small vertical stagger per term
            offsets_y = np.linspace(-0.24, -0.04, k) if k > 1 else np.array([-0.14])
            for t in range(k):
                yt = y + offsets_y[t]
                ax.errorbar([oc_n[r, t]], [yt], xerr=[osig_n[r, t]], fmt="none",
                            ecolor=color, elinewidth=0.65, alpha=0.52, capsize=0, zorder=2)
                ax.scatter([oc_n[r, t]], [yt], s=18, marker="D",
                           facecolor=color, edgecolor=INK, linewidths=0.45, zorder=4)
            # initial uniform linspace centers at upper sub-row
            ax.scatter(ic_n[r], np.full(k, y + 0.22), s=17, marker="o",
                       facecolor=WHITE, edgecolor=FAINT, linewidths=0.75, zorder=3)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.65, nf - 0.35)
        ax.set_xticks([0.0, 0.5, 1.0])
        ax.set_xticklabels(["0", "0.5", "1"])
        ax.set_yticks(ypos)
        if i == 0:
            ax.set_yticklabels([FEATURE_LABELS[f] for f in features], fontsize=7.0)
            ax.set_ylabel("Variable de entrada")
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel("Universo normalizado [0, 1]")
        ref_meta = {"A": "s=50, f=4", "B": "s=30, f=4", "C": "s=40, f=5"}.get(sys, "n=1")
        ax.set_title(f"Sistema {sys} · K={k} (n=1: {ref_meta})", fontsize=7.4, pad=4)
        clean_axes(ax, "x")
    handles = [
        Line2D([0], [0], ls="none", marker="o", markersize=4.4, markerfacecolor=WHITE,
               markeredgecolor=FAINT, markeredgewidth=0.9,
               label="Centros iniciales (linspace uniforme)"),
    ]
    for sys in systems:
        handles.append(Line2D([0], [0], ls="none", marker="D", markersize=4.2,
                              markerfacecolor=SYSTEM_COLOR[sys], markeredgecolor=INK,
                              markeredgewidth=0.6,
                              label=f"Sistema {sys}: centro optimizado ± σ"))
    fig.legend(handles=handles, loc="outside upper center", ncol=2, frameon=False,
               handlelength=1.2, columnspacing=1.5, handletextpad=0.35, fontsize=6.6)
    return save_figure(fig, out_dir, "iris_fig06_reconfiguracion_mfs")


def fig07_confusion(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    aud = pd.read_csv(resolve_artifact(tag, "final_auditoria_aciertos_fallas_por_cultivo"))
    pares = pd.read_csv(resolve_artifact(tag, "final_pares_confundidos_test"))
    model = "GA+ANFIS B"
    a = aud[aud["model"] == model].copy()
    if a.empty:
        raise ValueError(f"No audit rows for {model}")
    crops = sorted(a["crop"].unique().tolist())
    idx = {c: i for i, c in enumerate(crops)}
    n = len(crops)
    mat = np.zeros((n, n), dtype=float)
    n_folds = int(round(a["n_folds_evaluated"].iloc[0]))
    for _, row in a.iterrows():
        i = idx[row["crop"]]
        mat[i, i] = round(float(row["TP_mean"]) * n_folds)
    for _, row in pares.iterrows():
        r = row["Cultivo_Real"]
        c = row["Cultivo_Predicho"]
        if r not in idx or c not in idx:
            raise ValueError(f"Pair crop missing from audit: {r!r}, {c!r}")
        mat[idx[r], idx[c]] += float(row["Conteo_Fallas"])
    fn_total = float((a["FN_mean"] * n_folds).sum())
    if abs(mat.sum() - (mat.diagonal().sum() + fn_total)) > 1e-6:
        raise ValueError("Confusion matrix does not reconcile with audit FN")
    row_sums = mat.sum(axis=1)
    total = mat.sum()
    diag = mat.diagonal().sum()

    cmap = LinearSegmentedColormap.from_list(
        "gruvbox_seq_purple", ["#EFE4EB", "#D6B5C6", "#B16286", "#7A3F5C", INK]
    )
    cmap.set_bad(WHITE)
    norm = LogNorm(vmin=1, vmax=max(500, mat.max()))
    height = 6.35 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    ax = fig.add_subplot(111)
    masked = np.ma.masked_where(mat == 0, mat)
    im = ax.imshow(masked, cmap=cmap, norm=norm,
                   interpolation="nearest", aspect="equal", zorder=2)
    # cell grid
    ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="#E3D9C8", linewidth=0.35, alpha=0.9)
    ax.tick_params(which="minor", length=0)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(crops, rotation=52, ha="right", fontsize=6.1)
    ax.set_yticklabels(crops, fontsize=6.3)
    ax.tick_params(axis="both", which="major", length=0, pad=2.0)
    ax.set_xlabel("Cultivo predicho")
    ax.set_ylabel("Cultivo real")
    for sp in ax.spines.values():
        sp.set_color(GRID)
        sp.set_linewidth(0.5)
    # diagonal counts + top off-diagonal counts
    for r in range(n):
        for c in range(n):
            v = mat[r, c]
            if r == c:
                ax.text(c, r, f"{int(v)}", ha="center", va="center", fontsize=5.2,
                        color=readable_text_on(cmap(norm(v))), zorder=5)
            elif v >= 10:
                ax.text(c, r, f"{int(v)}", ha="center", va="center", fontsize=5.4,
                        color=readable_text_on(cmap(norm(v))), zorder=5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.036, pad=0.025, shrink=0.78)
    cbar.set_label("Muestras por celda (escala log)", fontsize=7.0)
    cbar.ax.tick_params(labelsize=6.3, width=0.6, length=2.2)
    cbar.outline.set_linewidth(0.5)
    cbar.outline.set_edgecolor(GRID)
    cbar.set_ticks([1, 10, 100, 500])
    cbar.ax.set_yticklabels(["1", "10", "100", "500"])
    ax.text(0.0, 1.022, f"{model} · {n_folds} bloques · 500 muestras por cultivo",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=6.6, color=INK2)
    ax.text(1.0, 1.022, f"Exactitud global {100.0 * diag / total:.1f} % "
                        f"({int(diag)}/{int(total)})",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6, color=INK2)
    return save_figure(fig, out_dir, "iris_fig07_matriz_confusion")


def bar_style_for_model(model: str) -> Dict[str, object]:
    if model in AUX_STYLE:
        st = dict(AUX_STYLE[model])
        st["facecolor"] = st["color"] if st.get("filled", True) else WHITE
        st["edgecolor"] = st["color"]
        return st
    for fam, sys in MODEL_ORDER:
        if model_label(fam, sys) == model:
            return style_of(fam, sys)
    # generic fallback
    st = dict(FAMILY_STYLE["GA+ANFIS"])
    st["color"] = MUTED
    st["facecolor"] = MUTED
    st["edgecolor"] = MUTED
    return st


def fig08_permutation(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    pm = pd.read_csv(resolve_artifact(tag, "final_comparativa_permutation_importance"))
    model_order = ["Random Forest", "GA+ANN", "FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    present_models = [m for m in model_order if m in set(pm["model"])]
    feat_order = (pm.groupby("feature")["importance_mean"].mean()
                  .sort_values(ascending=False).index.tolist())
    height = 4.55 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    ax = fig.add_subplot(111)
    nf = len(feat_order)
    nm = len(present_models)
    bar_h = 0.135
    step = 0.165
    ypos = np.arange(nf)
    all_max = 0.0
    for j, model in enumerate(present_models):
        st = bar_style_for_model(model)
        d = pm[pm["model"] == model].set_index("feature").loc[feat_order]
        means = d["importance_mean"].to_numpy(float)
        stds = d["importance_std"].fillna(0).to_numpy(float)
        off = (j - (nm - 1) / 2.0) * step
        ax.barh(ypos + off, means, height=bar_h,
                facecolor=tint(st["color"], 0.55), edgecolor=st["color"],
                hatch=st["hatch"], linewidth=0.75, zorder=3)
        ax.errorbar(means, ypos + off, xerr=stds, fmt="none", ecolor=INK2,
                    elinewidth=0.55, capsize=1.1, capthick=0.55, zorder=4)
        all_max = max(all_max, float(np.max(means + stds)))
    ax.set_yticks(ypos)
    ax.set_yticklabels([FEATURE_LABELS[f] for f in feat_order], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, all_max * 1.08 + 0.02)
    ax.set_xlabel("Importancia por permutación · Δ Macro F1 (media ± DE; 25 bloques)")
    clean_axes(ax, "x")
    handles = []
    for model in present_models:
        st = bar_style_for_model(model)
        handles.append(Patch(facecolor=tint(st["color"], 0.55), edgecolor=st["color"],
                             hatch=st["hatch"], linewidth=0.75, label=model))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles),
               frameon=False, handlelength=1.6, handletextpad=0.45, columnspacing=1.1)
    return save_figure(fig, out_dir, "iris_fig08_permutation_importance")


# ---------------------------------------------------------------------------
# Rigour figures
# ---------------------------------------------------------------------------
def fig_rigor01_cd(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    df = load_kfold(tag)
    models = [
        ("MLP Base", ""), ("GA+ANN", ""),
        ("FIS Puro", "B"), ("GA+FIS", "B"),
        ("ANFIS sin GA", "B"), ("GA+ANFIS", "B"),
    ]
    series = {}
    for fam, sys in models:
        sub = df[(df["family"] == fam) & (df["sys"] == sys)][["seed", "fold", "test_macro_f1"]]
        series[model_label(fam, sys)] = sub.set_index(["seed", "fold"])["test_macro_f1"]
    piv = pd.DataFrame(series).dropna(axis=0, how="any")
    N, k = piv.shape
    ranks = piv.rank(axis=1, ascending=False, method="average")
    avg = ranks.mean(axis=0)
    sums = ranks.sum(axis=0)
    chi2 = 12.0 / (N * k * (k + 1)) * float(np.sum(sums ** 2)) - 3.0 * N * (k + 1)
    try:
        from scipy.stats import chi2 as chi2_dist, studentized_range
        p_friedman = float(chi2_dist.sf(chi2, k - 1))
        q = float(studentized_range.ppf(0.95, k, np.inf) / math.sqrt(2.0))
    except Exception:
        p_friedman = float("nan")
        q = 2.85
    cd = q * math.sqrt(k * (k + 1) / (6.0 * N))

    order = sorted(avg.index.tolist(), key=lambda m: avg[m])
    model_styles = {model_label(f, s): (f, s) for f, s in models}
    n = len(order)
    height = 3.0 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    ax = fig.add_subplot(111)
    ys = {m: (n - 1 - i) for i, m in enumerate(order)}
    for m in order:
        fam, sys = model_styles[m]
        st = style_of(fam, sys)
        y = ys[m]
        r = float(avg[m])
        ax.hlines(y, 1.0, r, color=st["color"], alpha=0.45, lw=1.3, zorder=1)
        ax.scatter(r, y, s=58, marker=st["marker"], facecolor=st["facecolor"],
                   edgecolor=st["edgecolor"], linewidths=0.95, zorder=4)
        ax.text(r + 0.12, y, f"{r:.2f}", va="center", ha="left", fontsize=6.4, color=INK2)
    ax.set_yticks([ys[m] for m in order])
    ax.set_yticklabels(order, fontsize=7.2)
    ax.set_xlim(0.95, 6.95)
    ax.set_ylim(-0.85, k + 0.42)
    ax.set_xticks(range(1, k + 1))
    ax.set_xlabel("Rango medio de Friedman (1 = mejor) · N = 25 bloques")
    clean_axes(ax, "x")

    # maximal cliques of non-significant differences (Nemenyi, alpha=0.05)
    nodes = list(range(n))
    connected = lambda i, j: abs(float(avg[order[i]]) - float(avg[order[j]])) <= cd
    cliques = []
    for size in range(n, 1, -1):
        for combo in itertools.combinations(nodes, size):
            if all(connected(i, j) for i, j in itertools.combinations(combo, 2)):
                if not any(set(combo).issubset(set(c)) for c in cliques):
                    cliques.append(combo)
    for idx, clique in enumerate(cliques):
        yvals = [ys[order[i]] for i in clique]
        xb = 6.28 + 0.15 * idx
        ax.plot([xb, xb], [min(yvals) - 0.25, max(yvals) + 0.25],
                color=FAINT, lw=0.85, zorder=2)
        ax.plot([xb - 0.06, xb], [min(yvals) - 0.25, min(yvals) - 0.25],
                color=FAINT, lw=0.85)
        ax.plot([xb - 0.06, xb], [max(yvals) + 0.25, max(yvals) + 0.25],
                color=FAINT, lw=0.85)
        ax.text(xb + 0.035, (min(yvals) + max(yvals)) / 2.0, "n.s.",
                rotation=90, ha="left", va="center", fontsize=6.0, color=FAINT)

    # CD reference bar above the rows
    y_cd = k + 0.02
    ax.plot([1.0, 1.0 + cd], [y_cd, y_cd], color=INK2, lw=1.4, zorder=3)
    ax.plot([1.0, 1.0], [y_cd - 0.09, y_cd + 0.09], color=INK2, lw=0.9)
    ax.plot([1.0 + cd, 1.0 + cd], [y_cd - 0.09, y_cd + 0.09], color=INK2, lw=0.9)
    ax.text(1.0 + cd + 0.13, y_cd, f"CD Nemenyi (α=0.05) = {cd:.2f}",
            ha="left", va="center", fontsize=6.4, color=INK2)
    stats_txt = (f"Friedman χ²({k - 1}) = {chi2:.2f}, {format_p(p_friedman)}\n"
                 f"Barras [ ]: sin diferencia significativa (CD = {cd:.2f})")
    ax.text(3.35, 4.72, stats_txt, ha="left", va="top",
            fontsize=6.2, color=INK2,
            bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=GRID, lw=0.6))
    return save_figure(fig, out_dir, "iris_rigor01_friedman_nemenyi")


def _block_masks(tag: str) -> Dict[str, Dict[Tuple[str, str], List[np.ndarray]]]:
    df = load_kfold(tag)
    runs = load_runs(tag)
    mask_by_key: Dict[str, List[int]] = {}
    for r in runs:
        if "best_mask" in r and r.get("run_key"):
            mask_by_key.setdefault(str(r["run_key"]), []).append(r["best_mask"])
    groups: Dict[str, Dict[Tuple[str, str], List[np.ndarray]]] = {}
    for fam in ("GA+ANFIS", "GA+FIS"):
        groups[fam] = {}
        for sys in ("A", "B", "C"):
            keys = df[(df["family"] == fam) & (df["sys"] == sys)].sort_values(
                ["seed", "fold"])["run_key"].tolist()
            masks = []
            for key in keys:
                if key not in mask_by_key:
                    raise KeyError(f"best_mask missing for run_key={key}")
                masks.append(np.asarray(mask_by_key[key][0], dtype=bool))
            groups[fam][(fam, sys)] = masks
    return groups


def fig_rigor02_stability(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    groups = _block_masks(tag)
    order = [(fam, sys) for fam in ("GA+ANFIS", "GA+FIS") for sys in ("A", "B", "C")]
    block_scores: Dict[Tuple[str, str], np.ndarray] = {}
    rule_freq: Dict[Tuple[str, str], np.ndarray] = {}
    for fam, sys in order:
        masks = groups[fam][(fam, sys)]
        M = np.asarray(masks, dtype=bool)
        n_blocks = M.shape[0]
        per_block = np.zeros(n_blocks, dtype=float)
        union_all = np.any(M, axis=0)
        for i in range(n_blocks):
            vals = []
            for j in range(n_blocks):
                if i == j:
                    continue
                inter = np.logical_and(M[i], M[j]).sum()
                union = np.logical_or(M[i], M[j]).sum()
                vals.append(inter / union if union else 1.0)
            per_block[i] = float(np.mean(vals))
        block_scores[(fam, sys)] = per_block
        rule_freq[(fam, sys)] = M.mean(axis=0)

    height = 3.65 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.16, 1.0], wspace=0.07)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    rng = np.random.default_rng(20261224)
    ys = {g: (len(order) - 1 - i) for i, g in enumerate(order)}
    for g in order:
        fam, sys = g
        st = style_of(fam, sys)
        y = ys[g]
        vals = block_scores[g]
        jitter = rng.uniform(-0.17, 0.17, size=len(vals))
        ax1.scatter(vals, y + jitter, s=15, marker=st["marker"], facecolor=st["color"],
                    edgecolor=INK, linewidths=0.35, alpha=0.7, zorder=2)
        mean, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        ax1.errorbar([mean], [y], xerr=[sd], fmt="none", ecolor=INK,
                     elinewidth=1.0, capsize=2.0, capthick=0.8, zorder=4)
        ax1.plot([mean, mean], [y - 0.28, y + 0.28], color=INK, lw=1.5, zorder=5)
        ax1.text(0.565, y, f"{mean:.3f}", ha="right", va="center", fontsize=6.2, color=INK2)
    x_header_y = max(ys.values()) + 0.34
    ax1.text(0.565, x_header_y, "media", ha="right", va="bottom", fontsize=5.8, color=FAINT)
    ax1.set_yticks([ys[g] for g in order])
    ax1.set_yticklabels([f"{fam} {sys}" for fam, sys in order], fontsize=6.9)
    ax1.set_xlim(0.0, 0.58)
    ax1.set_ylim(-0.65, max(ys.values()) + 0.58)
    ax1.set_xlabel("Jaccard medio por bloque (25 bloques; media ± DE)")
    clean_axes(ax1, "x")
    ax1.text(-0.12, 1.025, "a", transform=ax1.transAxes, fontsize=9.5,
             fontweight="bold", ha="left", va="bottom")

    sys_marker = {"A": "o", "B": "s", "C": "^"}
    for fam, sys in order:
        freq = np.sort(rule_freq[(fam, sys)])
        y = np.arange(1, len(freq) + 1) / len(freq)
        ax2.plot(freq, y, color=SYSTEM_COLOR[sys], ls="-" if fam == "GA+ANFIS" else "--",
                 lw=1.35, zorder=3 if fam == "GA+ANFIS" else 2)
        ax2.plot(freq[::16], y[::16], ls="none", marker=sys_marker[sys], markersize=3.1,
                 markerfacecolor=WHITE, markeredgecolor=SYSTEM_COLOR[sys],
                 markeredgewidth=0.75, zorder=4)
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.0)
    ax2.set_xlabel("Fracción de bloques con la regla activa")
    ax2.set_ylabel("Proporción de reglas (ECDF)")
    clean_axes(ax2, "both")
    ax2.text(-0.10, 1.025, "b", transform=ax2.transAxes, fontsize=9.5,
             fontweight="bold", ha="left", va="bottom")
    ax1.legend(
        handles=[
            Line2D([0], [0], ls="none", marker="D", markersize=4.2,
                   markerfacecolor=MUTED, markeredgecolor=INK, label="GA+ANFIS"),
            Line2D([0], [0], ls="none", marker="^", markersize=4.2,
                   markerfacecolor=MUTED, markeredgecolor=INK, label="GA+FIS"),
        ],
        loc="lower left", frameon=True, facecolor=WHITE, edgecolor=GRID,
        fontsize=5.8, handletextpad=0.3, borderpad=0.25,
    )
    handles_b = []
    for sys in ("A", "B", "C"):
        for fam in ("GA+ANFIS", "GA+FIS"):
            handles_b.append(Line2D([0], [0], color=SYSTEM_COLOR[sys],
                                    ls="-" if fam == "GA+ANFIS" else "--", lw=1.25,
                                    marker=sys_marker[sys], markersize=3.0,
                                    markerfacecolor=WHITE, markeredgecolor=SYSTEM_COLOR[sys],
                                    markeredgewidth=0.75,
                                    label=f"{fam} {sys}"))
    ax2.legend(handles=handles_b, loc="upper left", ncol=2, frameon=True,
               facecolor=WHITE, edgecolor=GRID, fontsize=5.3,
               handlelength=1.4, handletextpad=0.35, columnspacing=0.6, borderpad=0.25)
    return save_figure(fig, out_dir, "iris_rigor02_estabilidad_poda")


def calibration_path(tag: str) -> Path:
    return ROOT / "results" / f"final_calibration_samples{_suffix(tag)}.csv"


def load_calibration_samples(tag: str) -> Optional[pd.DataFrame]:
    p = calibration_path(tag)
    if not p.exists():
        return None
    df = pd.read_csv(p)
    required = {"model", "confidence", "correct"}
    if not required.issubset(df.columns):
        raise ValueError(f"Calibration hook {p} must contain columns {sorted(required)}")
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")
    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df = df.dropna(subset=["model", "confidence", "correct"]).copy()
    df["confidence"] = df["confidence"].clip(0.0, 1.0)
    df["correct"] = df["correct"].astype(float).clip(0.0, 1.0)
    return df


def fig_rigor03_calibration(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    height = 2.95 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.1], wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    tx = fig.add_subplot(gs[0, 1])
    tx.axis("off")
    ax.plot([0, 1], [0, 1], color=FAINT, lw=1.0, ls=(0, (4, 3)), zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel("Confianza media por bin")
    ax.set_ylabel("Exactitud observada")
    clean_axes(ax, "both")
    ax.set_aspect("equal", adjustable="box")

    samples = load_calibration_samples(tag)
    if samples is None or samples.empty:
        ax.text(0.5, 0.56, "PLACEHOLDER", transform=ax.transAxes, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#CC241D",
                bbox=dict(boxstyle="round,pad=0.35", fc=WHITE, ec="#CC241D", lw=0.9))
        ax.text(0.5, 0.41, "Sin datos de calibración por muestra", transform=ax.transAxes,
                ha="center", va="center", fontsize=6.8, color=INK2,
                bbox=dict(boxstyle="round,pad=0.2", fc=WHITE, ec="none", alpha=0.9))
        ax.text(0.5, 0.30, "curva de fiabilidad no disponible", transform=ax.transAxes,
                ha="center", va="center", fontsize=6.2, color=FAINT,
                bbox=dict(boxstyle="round,pad=0.2", fc=WHITE, ec="none", alpha=0.9))
        tx.text(0.0, 1.0, "Hook de calibración (pendiente)", transform=tx.transAxes,
                ha="left", va="top", fontsize=8.0, fontweight="bold", color=INK2)
        tx.text(0.0, 0.85,
                "Archivo esperado:\n"
                f"  results/{calibration_path(tag).name}\n"
                "Columnas: model, confidence, correct (0/1)\n\n"
                "Métricas previstas por modelo:",
                transform=tx.transAxes, ha="left", va="top",
                fontsize=6.6, color=INK2, linespacing=1.42)
        tx.text(0.04, 0.56,
                r"$\mathrm{ECE} = \sum_b \frac{n_b}{N}\,|\mathrm{acc}_b - \mathrm{conf}_b|$",
                transform=tx.transAxes, ha="left", va="top", fontsize=6.6, color=INK2)
        tx.text(0.04, 0.42,
                r"$\mathrm{Brier} = \frac{1}{N}\sum_i (p_i - y_i)^2$",
                transform=tx.transAxes, ha="left", va="top", fontsize=6.6, color=INK2)
        tx.text(0.0, 0.25,
                "Estado actual: no existe el archivo. La auditoría\n"
                "de inferencia solo contiene 2 casos con confianza.\n"
                "No se grafican puntos inventados.",
                transform=tx.transAxes, ha="left", va="top",
                fontsize=6.6, color=INK2, linespacing=1.42)
    else:
        bins = np.linspace(0.0, 1.0, 6)
        for i, (model, d) in enumerate(samples.groupby("model")):
            st = bar_style_for_model(str(model))
            conf = d["confidence"].to_numpy(float)
            corr = d["correct"].to_numpy(float)
            idx = np.clip(np.digitize(conf, bins[1:-1], right=True), 0, len(bins) - 2)
            xs, ys, ns = [], [], []
            for b in range(len(bins) - 1):
                m = idx == b
                if m.any():
                    xs.append(float(conf[m].mean()))
                    ys.append(float(corr[m].mean()))
                    ns.append(int(m.sum()))
            ece = sum(n / max(len(d), 1) * abs(yb - xb) for xb, yb, n in zip(xs, ys, ns))
            brier = float(np.mean((conf - corr) ** 2))
            ax.plot(xs, ys, color=st["color"], ls=st["ls"], lw=1.2,
                    marker=st["marker"], markersize=4.6,
                    markerfacecolor=st["facecolor"], markeredgecolor=st["edgecolor"],
                    label=f"{model} · ECE={ece:.3f}, Brier={brier:.3f}")
        ax.legend(loc="upper left", frameon=False, fontsize=6.2, handlelength=1.8)
        tx.text(0.0, 1.0, "Calibración por modelo", transform=tx.transAxes,
                ha="left", va="top", fontsize=8.0, fontweight="bold", color=INK2)
        tx.text(0.0, 0.88, f"Fuente: results/{calibration_path(tag).name}\n"
                           "Bins de confianza equiprobables en amplitud (5 bins).\n"
                           "ECE y Brier calculados sobre las muestras del hook.",
                transform=tx.transAxes, ha="left", va="top", fontsize=6.9,
                color=INK2, linespacing=1.45)
    return save_figure(fig, out_dir, "iris_rigor03_calibracion_hook")


# ---------------------------------------------------------------------------
# Conceptual figures
# ---------------------------------------------------------------------------
def _draw_pipeline_box(ax: plt.Axes, x: float, y: float, w: float, h: float,
                       title: str, body: str, accent: str) -> None:
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0",
                         facecolor=WHITE, edgecolor=INK2, linewidth=0.8, zorder=1)
    ax.add_patch(box)
    ax.add_patch(Rectangle((x + 0.9, y + 1.0), 0.9, h - 2.0, facecolor=accent,
                           edgecolor="none", zorder=2))
    ax.text(x + 2.8, y + h - 4.3, title, ha="left", va="top", fontsize=7.2,
            fontweight="bold", color=INK2, zorder=3)
    ax.text(x + 2.8, y + h - 9.2, body, ha="left", va="top", fontsize=6.1,
            color=INK2, linespacing=1.38, zorder=3)


def fig_concept01_architecture(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    # real counts fixed by the project artifacts (not a data plot, a pipeline map)
    df = load_kfold(tag)
    n_runs_kfold = len(df)
    n_models = int(df["model"].nunique())
    pf = pd.read_csv(resolve_artifact(tag, "final_pareto_front"))
    n_pareto = len(pf)
    runs = load_runs(tag)
    n_total = len(runs)

    height = 3.15 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    ax = fig.add_subplot(111)
    ax.set_xlim(0, 100)
    ax.set_ylim(2, 49)
    ax.axis("off")

    _draw_pipeline_box(
        ax, 1.5, 20.0, 18.0, 27.0, "Datos y splits",
        "2200 filas · 22 cultivos\n7 variables\n"
        "60/20/20 estratificado\n5 semillas × 5 folds\n"
        f"25 bloques ({n_models} mod.)",
        INK2,
    )
    _draw_pipeline_box(
        ax, 22.0, 20.0, 18.5, 27.0, "Base difusa",
        "MFs: linspace uniforme\nReglas: K-Means (k=K)\n"
        "A: K=3 · 66 reglas\nB: K=5 · 110 reglas\nC: K=7 · 154 reglas",
        SYSTEM_COLOR["A"],
    )
    _draw_pipeline_box(
        ax, 43.0, 20.0, 18.5, 27.0, "Optimización",
        "RF · DT · MLP · FIS · ANFIS\nGA+ANN (arquitectura)\n"
        "PyGAD: máscara binaria\n+ centros y σ\nGA+FIS · GA+ANFIS",
        "#D65D0E",
    )
    _draw_pipeline_box(
        ax, 64.0, 20.0, 15.5, 27.0, "Validación",
        "Macro F1 val.\nPoda reglas/TP\nCobertura\n"
        "Pesos W1–W4\n(12 runs Pareto)",
        MUTED,
    )
    _draw_pipeline_box(
        ax, 82.0, 20.0, 16.5, 27.0, "Test aislado",
        "Macro F1 / Acc.\nκ y MCC (16 mod.)\nAblación · Perm.\n"
        "Friedman/Nemenyi\nWilcoxon–Holm",
        SYSTEM_COLOR["B"],
    )
    # forward arrows
    for x0, x1 in ((19.8, 21.7), (40.8, 42.7), (61.8, 63.7), (79.8, 81.7)):
        ax.add_patch(FancyArrowPatch((x0, 33.5), (x1, 33.5), arrowstyle="-|>",
                                     mutation_scale=8.5, lw=1.1, color=INK2, zorder=4))
    # feedback arrow (fitness strictly from Validación -> Optimización, never Test)
    ax.plot([71.75, 71.75], [20.0, 11.5], color=INK2, lw=1.05, zorder=3)
    ax.plot([71.75, 52.25], [11.5, 11.5], color=INK2, lw=1.05, zorder=3)
    ax.add_patch(FancyArrowPatch((52.25, 11.5), (52.25, 19.6), arrowstyle="-|>",
                                 mutation_scale=8.5, lw=1.1, color=INK2, zorder=4))
    ax.text(62.0, 12.6, "fitness (solo Validación; Test aislado)", ha="center", va="bottom",
            fontsize=5.7, color=INK2, zorder=5,
            bbox=dict(boxstyle="round,pad=0.22", fc=WHITE, ec=GRID, lw=0.45))
    ax.text(1.5, 5.2,
            f"Campaña oficial: {n_total}/{n_total} runs + 25 RF supl. = "
            f"{n_runs_kfold} bloques K-Fold + {n_pareto} Pareto (W1–W4) + 2 ablaciones",
            ha="left", va="center", fontsize=6.1, color=INK2)
    return save_figure(fig, out_dir, "iris_concept01_architecture")


def fig_concept02_graphical_abstract(tag: str, out_dir: Path, width_in: float = 7.1) -> List[Path]:
    df = load_kfold(tag)
    means = df.groupby(["family", "sys"])["test_macro_f1"].mean()
    picked = [
        ("Decision Tree", ""), ("GA+ANFIS", "C"), ("GA+ANFIS", "B"), ("GA+ANN", ""),
        ("GA+ANFIS", "A"), ("ANFIS sin GA", "B"), ("FIS Puro", "C"), ("MLP Base", ""),
    ]
    picked = [(f, s) for f, s in picked if (f, s) in means.index]
    picked.sort(key=lambda fs: float(means.loc[fs]), reverse=True)

    height = 3.95 * (width_in / 7.1)
    fig = plt.figure(figsize=(width_in, height), layout="constrained")
    gs = fig.add_gridspec(2, 3, height_ratios=[3.2, 0.48],
                          width_ratios=[1.30, 0.96, 1.14], hspace=0.14, wspace=0.32)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[0, 2])
    foot = fig.add_subplot(gs[1, :])
    foot.axis("off")

    # --- 1. K-Fold performance ---
    n = len(picked)
    ys = np.arange(n)[::-1]
    x0 = 0.90
    for y, (fam, sys) in zip(ys, picked):
        st = style_of(fam, sys)
        v = float(means.loc[(fam, sys)])
        ax1.hlines(y, x0, v, color=st["color"], alpha=0.35, lw=1.0, zorder=1)
        ax1.scatter(v, y, s=34, marker=st["marker"], facecolor=st["facecolor"],
                    edgecolor=st["edgecolor"], linewidths=0.85, zorder=4)
        ax1.text(0.995, y, f"{v:.3f}", va="center", ha="left", fontsize=5.8, color=INK2)
    max_pick = max(float(means.loc[p]) for p in picked)
    ax1.set_yticks(ys)
    ax1.set_yticklabels([model_label(f, s) for f, s in picked], fontsize=6.6)
    ax1.set_xlim(x0, max(1.035, max_pick + 0.052))
    ax1.set_ylim(-0.65, n - 0.35)
    ax1.set_xticks([0.90, 0.95, 1.00])
    ax1.set_xlabel("Macro F1 test · media de 25 bloques", fontsize=6.9)
    clean_axes(ax1, "x")
    ax1.set_title("1 · Rendimiento", loc="left", fontsize=7.4, fontweight="bold", pad=4)

    # --- 2. GA+ANFIS pruning ---
    systems = [s for s in ["A", "B", "C"]
               if ((df["family"] == "ANFIS sin GA") & (df["sys"] == s)).any()
               and ((df["family"] == "GA+ANFIS") & (df["sys"] == s)).any()]
    rule_pruned, param_pruned = [], []
    for sys in systems:
        base = df[(df["family"] == "ANFIS sin GA") & (df["sys"] == sys)]
        ga = df[(df["family"] == "GA+ANFIS") & (df["sys"] == sys)]
        rule_pruned.append(100.0 * (1.0 - ga["active_rules"].mean() / base["active_rules"].mean()))
        param_pruned.append(100.0 * (1.0 - ga["trainable_params"].mean() / base["trainable_params"].mean()))
    xpos = np.arange(len(systems))
    bw = 0.32
    b1 = ax2.bar(xpos - bw / 2, rule_pruned, width=bw, facecolor=tint(INK2, 0.62),
                 edgecolor=INK2, hatch="///", linewidth=0.75, label="Reglas")
    b2 = ax2.bar(xpos + bw / 2, param_pruned, width=bw, facecolor=tint(FAINT, 0.52),
                 edgecolor=FAINT, hatch="...", linewidth=0.75, label="Parámetros")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.6, f"{h:.0f}%",
                     ha="center", va="bottom", fontsize=4.6, color=INK2)
    k_vals = {"A": 3, "B": 5, "C": 7}
    ax2.set_xticks(xpos)
    ax2.set_xticklabels([f"{s}\nK={k_vals.get(s, '?')}" for s in systems], fontsize=6.6,
                        linespacing=1.05)
    ax2.set_xlabel("Sistema", fontsize=6.9)
    ax2.set_ylim(0, 86)
    ax2.set_ylabel("Reducción vs ANFIS sin GA (%)", fontsize=6.8)
    clean_axes(ax2, "y")
    ax2.set_title("2 · Poda GA+ANFIS", loc="left", fontsize=7.4, fontweight="bold", pad=4)
    ax2.legend(loc="upper left", bbox_to_anchor=(0.0, 0.99), frameon=False, fontsize=5.5,
               handlelength=1.2, labelspacing=0.22, borderaxespad=0.0)

    # --- 3. Limits: GA+FIS negative, coverage repair positive ---
    delta_rows = []
    for sys in systems:
        base = df[(df["family"] == "FIS Puro") & (df["sys"] == sys)]
        ga = df[(df["family"] == "GA+FIS") & (df["sys"] == sys)]
        b = base.set_index(["seed", "fold"])["test_macro_f1"]
        g = ga.set_index(["seed", "fold"])["test_macro_f1"]
        common = b.index.intersection(g.index)
        delta_rows.append((f"GA+FIS {sys} (n=25)", float((g.loc[common] - b.loc[common]).mean()),
                           MUTED, "xx"))
    runs = load_runs(tag)
    cov = find_run(runs, "Coverage Ablation")
    cov_before = float(cov["macro_f1_before"])
    cov_after = float(cov["macro_f1_after"])
    cov_delta = cov_after - cov_before
    n_rec = int(np.sum(np.asarray(cov["active_before"]) == 0))
    delta_rows.append((f"Cobertura {cov.get('system', 'B')} (n=1)", cov_delta, INK2, "///"))
    ypos = np.arange(len(delta_rows))[::-1]
    for y, (lab, val, color, hatch) in zip(ypos, delta_rows):
        ax3.barh(y, val, height=0.56, facecolor=tint(color, 0.55), edgecolor=color,
                 hatch=hatch, linewidth=0.75, zorder=3)
        if val >= 0:
            ax3.text(val + 0.004, y, f"+{val:.3f}", va="center", ha="left",
                     fontsize=5.9, color=INK2)
        else:
            ax3.text(val - 0.004, y, f"−{abs(val):.3f}", va="center", ha="right",
                     fontsize=5.9, color=INK2)
    ax3.axvline(0.0, color=INK2, lw=0.75, zorder=2)
    ax3.set_yticks(ypos)
    ax3.set_yticklabels([r[0] for r in delta_rows], fontsize=6.4)
    ax3.set_xlim(-0.185, 0.088)
    ax3.set_ylim(-0.65, len(delta_rows) - 0.35)
    ax3.set_xticks([-0.10, 0.0])
    ax3.set_xticklabels(["−0.10", "0.00"], fontsize=6.2)
    ax3.set_xlabel("Δ Macro F1 test", fontsize=6.9)
    clean_axes(ax3, "x")
    ax3.set_title("3 · Límites", loc="left", fontsize=7.4, fontweight="bold", pad=4)

    # --- footer: central finding with real numbers ---
    dt_val = float(means.loc[("Decision Tree", "")])
    ga_vals = [float(means.loc[("GA+ANFIS", s)]) for s in systems if ("GA+ANFIS", s) in means.index]
    allp = rule_pruned + param_pruned
    line1 = (f"GA+ANFIS ({min(ga_vals):.3f}–{max(ga_vals):.3f}) se acerca a DT ({dt_val:.3f}) "
             f"con ≈{min(allp):.0f}–{max(allp):.0f} % menos reglas/parámetros; "
             f"GA+FIS no supera a FIS Puro.")
    line2 = f"Cobertura: {cov_before:.4f}→{cov_after:.4f} · {n_rec} cultivos recuperados."
    footer = line1 + "\n" + line2
    foot.text(0.5, 0.52, footer, ha="center", va="center", fontsize=6.4, color=INK2,
              transform=foot.transAxes, linespacing=1.35,
              bbox=dict(boxstyle="round,pad=0.38", fc=WHITE, ec=GRID, lw=0.7))
    return save_figure(fig, out_dir, "iris_concept02_graphical_abstract")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_all(tag: str, out_dir: Path, width_in: float = 7.1) -> Dict[str, List[Path]]:
    configure_matplotlib()
    df = load_kfold(tag)
    outputs: Dict[str, List[Path]] = {}
    outputs["fig01"] = fig01_kfold(df, out_dir, width_in)
    outputs["fig02"] = fig02_pareto(tag, out_dir, width_in)
    outputs["fig03"] = fig03_coverage(tag, out_dir, width_in)
    outputs["fig04"] = fig04_pruning_grid(tag, out_dir, width_in)
    outputs["fig05"] = fig05_rule_ablation(tag, out_dir, width_in)
    outputs["fig06"] = fig06_mfs(tag, out_dir, width_in)
    outputs["fig07"] = fig07_confusion(tag, out_dir, width_in)
    outputs["fig08"] = fig08_permutation(tag, out_dir, width_in)
    outputs["rigor01"] = fig_rigor01_cd(tag, out_dir, width_in)
    outputs["rigor02"] = fig_rigor02_stability(tag, out_dir, width_in)
    outputs["rigor03"] = fig_rigor03_calibration(tag, out_dir, width_in)
    outputs["concept01"] = fig_concept01_architecture(tag, out_dir, width_in)
    outputs["concept02"] = fig_concept02_graphical_abstract(tag, out_dir, width_in)
    return outputs


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the independent Iris/Gruvbox paper figure series "
                    "(8 main + 3 rigour + 2 conceptual; PDF/SVG/PNG 300 dpi)."
    )
    parser.add_argument("--tag", default="full",
                        help="Artifact tag to read from results/ (default: full → *_full.*)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT,
                        help=f"Output directory (default: {DEFAULT_OUT})")
    parser.add_argument("--width-in", type=float, default=7.1,
                        help="Figure width in inches (default: 7.1 for IEEE double-column; use 4.8 for LLNCS)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.output_dir).expanduser().resolve()
    try:
        outputs = build_all(args.tag, out_dir, args.width_in)
    except Exception as exc:
        print(f"[iris] ERROR: {exc}", file=__import__("sys").stderr)
        return 1
    n_files = sum(len(v) for v in outputs.values())
    print(f"[iris] tag={args.tag} -> {out_dir} (width={args.width_in}in)")
    for key, paths in outputs.items():
        if paths:
            print(f"[iris] {key:10s} {paths[0].stem} ({len(paths)} formats)")
    print(f"[iris] OK: {len(outputs)} figures, {n_files} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
