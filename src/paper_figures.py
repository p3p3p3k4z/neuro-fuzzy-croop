#!/usr/bin/env python3
"""Paper-ready figures and LaTeX master tables from the tagged final artifacts.

The script is independent of PyTorch and of the training pipeline: it only
reads the CSV/JSON artifacts written by ``run_final_experiments.py`` and
produces, under ``paper/`` by default:

* eight unified Main-Paper figures (vector PDF/SVG + 300 dpi PNG),
* three high-rigour figures (CD diagram, pruning stability, calibration),
* three master LaTeX tables (M1, M2 and M3).

Default inputs correspond to ``--tag full``.  The historical ``standard``
artifacts are resolved as a read-only fallback when ``--tag standard`` (or
``--tag final_standard``) is requested, because the legacy pipeline kept
their unsuffixed names and saved the runs JSON as
``results/final_runs_final_standard.json``.

Optional hooks (documented so the paper build never invents data):

* ``results/final_confusion_matrix_<tag>.csv`` -- raw 22x22 count matrix
  (otherwise reconstructed exactly from the audit CSV and the off-diagonal
  pair counts; otherwise a labelled placeholder is written).
* ``results/final_pruning_stability_<tag>.csv`` -- long table with columns
  ``system, seed, fold, rule_id, active`` (or ``crop, term_idx``) used to
  measure rule-pruning stability across seeds.  If fewer than two seeds are
  available, a labelled placeholder is written.
* ``results/final_calibration_<tag>.csv`` -- per-sample probabilities
  (``model, y_true, prob_<class>...`` or ``model, y_true, y_pred, prob``).
  If absent, a labelled placeholder with ``ECE = n/d`` and ``Brier = n/d``
  is written.

Use ``--dry-run`` to inspect source resolution and planned outputs without
writing anything.  ``--output-dir`` redirects both ``figures/`` and
``tables/`` (useful for smoke-rendering ``standard`` outside ``paper/``).
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, PowerNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
PAPER_DIR = PROJECT_ROOT / "paper"
DEFAULT_FIGURES_DIR = PAPER_DIR / "figures"
DEFAULT_TABLES_DIR = PAPER_DIR / "tables"

FIGURE_FORMATS = ("pdf", "svg", "png")
PNG_DPI = 300
LEGACY_TAGS = {"standard", "final_standard"}

# Okabe-Ito palette: distinguishable under the common colour-vision deficiencies.
OKABE = {
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "green": "#009E73",
    "orange": "#E69F00",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "gray": "#7F7F7F",
    "black": "#222222",
    "lightgray": "#D9D9D9",
}

FAMILY_ORDER = [
    "MLP Base",
    "Decision Tree",
    "FIS Puro",
    "ANFIS sin GA",
    "GA+ANN",
    "GA+FIS",
    "GA+ANFIS",
    "Random Forest",
]
FAMILY_COLORS = {
    "MLP Base": OKABE["sky"],
    "Decision Tree": OKABE["orange"],
    "FIS Puro": OKABE["blue"],
    "ANFIS sin GA": OKABE["green"],
    "GA+ANN": OKABE["purple"],
    "GA+FIS": OKABE["vermillion"],
    "GA+ANFIS": OKABE["yellow"],
    "Random Forest": OKABE["gray"],
}
FAMILY_LABELS_ES = {
    "MLP Base": "MLP Base",
    "Decision Tree": "Árbol de decisión",
    "FIS Puro": "FIS Puro",
    "ANFIS sin GA": "ANFIS sin GA",
    "GA+ANN": "GA+ANN",
    "GA+FIS": "GA+FIS",
    "GA+ANFIS": "GA+ANFIS",
    "Random Forest": "Random Forest",
}
SYSTEM_COLORS = {"A": OKABE["blue"], "B": OKABE["vermillion"], "C": OKABE["green"]}
SYSTEM_MARKERS = {"A": "o", "B": "s", "C": "^"}
CATEGORY_COLORS = {
    "Crítica": OKABE["vermillion"],
    "Moderada": OKABE["orange"],
    "Marginal/Redundante": OKABE["gray"],
}
CATEGORY_ORDER = ["Crítica", "Moderada", "Marginal/Redundante"]

# Logically grouped ordering used across the paper figures and tables.
CANONICAL_MODELS: List[Tuple[str, str]] = [
    ("MLP Base", "-"),
    ("Decision Tree", "-"),
    ("Random Forest", "-"),
    ("GA+ANN", "-"),
    ("FIS Puro", "A"),
    ("ANFIS sin GA", "A"),
    ("GA+FIS", "A"),
    ("GA+ANFIS", "A"),
    ("FIS Puro", "B"),
    ("ANFIS sin GA", "B"),
    ("GA+FIS", "B"),
    ("GA+ANFIS", "B"),
    ("FIS Puro", "C"),
    ("ANFIS sin GA", "C"),
    ("GA+FIS", "C"),
    ("GA+ANFIS", "C"),
]

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
FEATURE_LABELS_ES = {
    "N": "Nitrógeno (N)",
    "P": "Fósforo (P)",
    "K": "Potasio (K)",
    "temperature": "Temperatura",
    "humidity": "Humedad",
    "ph": "pH",
    "rainfall": "Precipitación",
}
UNIVERSES = {
    "N": (0.0, 140.0),
    "P": (5.0, 145.0),
    "K": (5.0, 205.0),
    "temperature": (8.0, 45.0),
    "humidity": (14.0, 100.0),
    "ph": (3.5, 10.0),
    "rainfall": (20.0, 300.0),
}
SYSTEM_MF_LABELS = {
    "A": ["Bajo", "Medio", "Alto"],
    "B": ["Muy Bajo", "Bajo", "Medio", "Alto", "Muy Alto"],
    "C": ["NVB", "NB", "NM", "ZE", "PM", "PB", "PVB"],
}
DEFAULT_CROPS = [
    "apple",
    "banana",
    "blackgram",
    "chickpea",
    "coconut",
    "coffee",
    "cotton",
    "grapes",
    "jute",
    "kidneybeans",
    "lentil",
    "maize",
    "mango",
    "mothbeans",
    "mungbean",
    "muskmelon",
    "orange",
    "papaya",
    "pigeonpeas",
    "pomegranate",
    "rice",
    "watermelon",
]

MAIN_FIGURES = [
    ("fig01_kfold_boxplot_f1", "final_kfold_boxplot_f1"),
    ("fig02_pareto_front_ABC", "final_pareto_front_ABC"),
    ("fig03_class_coverage_rice_jute", "final_class_coverage_rice_jute"),
    ("fig04_rule_pruning_heatmap_22xK", "final_rule_pruning_heatmap_22xK"),
    ("fig05_rule_ablation_importance", "final_rule_ablation_importance"),
    ("fig06_mfs_asymmetric_reconfig_ABC", "final_mfs_asymmetric_reconfig_ABC"),
    ("fig07_confusion_matrix_GA_ANFIS_B", "final_anfis_pygad_confusion_matrix"),
    ("fig08_permutation_importance", "final_comparativa_permutation_importance"),
]
RIGOR_FIGURES = [
    ("rigor01_cd_friedman_nemenyi", "CD diagram Friedman + Nemenyi"),
    ("rigor02_rule_pruning_stability", "Estabilidad de poda de reglas entre semillas"),
    ("rigor03_calibration_reliability", "Curva de calibración / fiabilidad (ECE, Brier)"),
]
MASTER_TABLES = [
    ("tabla_M1_comparativa_maestra", "Tabla M1: comparativa maestra de modelos (K-Fold)"),
    ("tabla_M2_pareto_significancia", "Tabla M2: compromiso Pareto y pruebas estadísticas"),
    ("tabla_M3_criticidad_reglas", "Tabla M3: criticidad de reglas (ablación leave-one-rule-out)"),
]


# ---------------------------------------------------------------------------
# Path resolution and generic helpers
# ---------------------------------------------------------------------------


@dataclass
class ArtifactResolver:
    """Resolve tagged artifact names while preserving legacy ``standard`` names."""

    tag: str
    results_dir: Path = RESULTS_DIR

    def candidates(self, stem: str, suffix: str) -> List[Path]:
        names: List[str] = []
        if self.tag in LEGACY_TAGS:
            names.append(f"{stem}{suffix}")
            names.append(f"{stem}_final_standard{suffix}")
            names.append(f"{stem}_standard{suffix}")
        else:
            names.append(f"{stem}_{self.tag}{suffix}")
            # Historical canonical files only when explicitly requested.
            if self.tag == "standard":
                names.append(f"{stem}{suffix}")
        # Preserve order while removing duplicates.
        seen = set()
        ordered = []
        for name in names:
            if name not in seen:
                seen.add(name)
                ordered.append(self.results_dir / name)
        return ordered

    def find(self, stem: str, suffix: str) -> Optional[Path]:
        for candidate in self.candidates(stem, suffix):
            if candidate.exists():
                return candidate
        return None

    def find_runs(self) -> Optional[Path]:
        candidates: List[Path] = []
        if self.tag in LEGACY_TAGS:
            candidates += [
                self.results_dir / "final_runs_final_standard.json",
                self.results_dir / "final_runs_standard.json",
                self.results_dir / "final_runs.json",
            ]
        else:
            candidates += [
                self.results_dir / f"final_runs_{self.tag}.json",
                self.results_dir / "final_runs.json",
            ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def find_best_chromosomes(self) -> Optional[Path]:
        return self.find("final_best_chromosomes", ".json")

    def find_hook(self, stem: str, suffix: str = ".csv") -> Optional[Path]:
        """Hook files may be tagged, or legacy-canonical for ``standard``."""
        return self.find(stem, suffix)


def _ensure_matplotlib_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.0,
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.22,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _clean_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    if grid_axis in ("x", "both"):
        ax.xaxis.grid(True, alpha=0.22, linewidth=0.6)
    if grid_axis in ("y", "both"):
        ax.yaxis.grid(True, alpha=0.22, linewidth=0.6)
    ax.set_axisbelow(True)


def _is_finite(value: Any) -> bool:
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _fmt_num(value: Any, decimals: int = 4, missing: str = "---") -> str:
    if not _is_finite(value):
        return missing
    return f"{float(value):.{decimals}f}"


def _fmt_int(value: Any, missing: str = "---") -> str:
    if not _is_finite(value):
        return missing
    return f"{int(round(float(value)))}"


def _fmt_pm(mean: Any, std: Any, decimals: int = 4, missing: str = "---") -> str:
    if not _is_finite(mean):
        return missing
    if not _is_finite(std):
        return f"{float(mean):.{decimals}f}"
    return f"{float(mean):.{decimals}f} $\\pm$ {float(std):.{decimals}f}"


def _fmt_p(value: Any, math_wrap: bool = True) -> str:
    if not _is_finite(value):
        return "n/d"
    p = float(value)
    if p == 0.0:
        # Never print a literal zero p-value; report a bound instead.
        return "$<10^{-300}$" if math_wrap else "<10^{-300}"
    if p >= 0.001:
        return f"{p:.6g}"
    mantissa, exponent = f"{p:.2e}".split("e")
    exponent_int = int(exponent)
    body = f"{mantissa}\\times 10^{{{exponent_int}}}"
    return f"${body}$" if math_wrap else body


def _tex_escape(text: Any) -> str:
    s = str(text)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in s)


def _display_model(family: str, system: str) -> str:
    if system in ("", "-", "nan", None) or pd.isna(system):
        return str(family)
    return f"{family} {system}"


def _model_color(family: str) -> str:
    return FAMILY_COLORS.get(str(family), OKABE["gray"])


def _empty_placeholder(path_base: Path, title: str, lines: Sequence[str], formats: Sequence[str] = FIGURE_FORMATS) -> List[Path]:
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    ax.axis("off")
    ax.text(
        0.5,
        0.72,
        title,
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        transform=ax.transAxes,
    )
    body = "\n".join(lines)
    ax.text(
        0.5,
        0.40,
        body,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#333333",
        transform=ax.transAxes,
        linespacing=1.55,
    )
    fig.tight_layout()
    paths = _save_figure(fig, path_base, formats=formats)
    return paths


def _save_figure(
    fig: plt.Figure,
    path_base: Path,
    formats: Sequence[str] = FIGURE_FORMATS,
    png_dpi: int = PNG_DPI,
) -> List[Path]:
    path_base.parent.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for fmt in formats:
        out = path_base.with_suffix(f".{fmt}")
        if fmt == "png":
            fig.savefig(out, dpi=png_dpi, facecolor="white", bbox_inches="tight")
        else:
            fig.savefig(out, format=fmt, facecolor="white", bbox_inches="tight")
        written.append(out)
    plt.close(fig)
    return written


def _read_csv_optional(path: Optional[Path]) -> Optional[pd.DataFrame]:
    if path is None or not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:  # pragma: no cover - defensive for partial files
        print(f"[warn] no se pudo leer {path}: {exc}", file=sys.stderr)
        return None


def _load_runs(path: Optional[Path]) -> List[Dict[str, Any]]:
    if path is None or not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - defensive for partial files
        print(f"[warn] no se pudo leer {path}: {exc}", file=sys.stderr)
        return []
    if isinstance(data, dict):
        runs = data.get("runs", [])
    elif isinstance(data, list):
        runs = data
    else:
        runs = []
    return runs if isinstance(runs, list) else []


def _crop_names(coverage_df: Optional[pd.DataFrame], falsas_df: Optional[pd.DataFrame]) -> List[str]:
    if falsas_df is not None and "crop" in falsas_df.columns and "cultivo_idx" in falsas_df.columns:
        try:
            order = (
                falsas_df[["cultivo_idx", "crop"]]
                .drop_duplicates()
                .sort_values("cultivo_idx")["crop"]
                .astype(str)
                .tolist()
            )
            if len(order) == 22:
                return order
        except Exception:
            pass
    if coverage_df is not None and "crop" in coverage_df.columns:
        try:
            seen: List[str] = []
            for c in coverage_df["crop"].astype(str).tolist():
                if c not in seen:
                    seen.append(c)
                    if len(seen) == 22:
                        return seen
        except Exception:
            pass
    return list(DEFAULT_CROPS)


def _parse_seed_fold_from_run_key(run: Dict[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    seed = run.get("seed")
    fold = run.get("fold")
    if seed is not None and fold is not None:
        try:
            return int(seed), int(fold)
        except Exception:
            pass
    key = str(run.get("run_key", ""))
    m_seed = re.search(r"seed=(\d+)", key)
    m_fold = re.search(r"fold=(\d+)", key)
    return (int(m_seed.group(1)) if m_seed else None, int(m_fold.group(1)) if m_fold else None)


def compute_kappa_mcc(falsas_df: Optional[pd.DataFrame]) -> Dict[str, Tuple[float, float]]:
    """Compute Cohen's kappa and Gorodkin multiclass MCC from per-crop TP/FN/FP.

    The per-crop contingency marginals are sufficient for both metrics because
    kappa depends only on observed accuracy and the product of row and column
    marginals, and Gorodkin's multiclass MCC depends on the trace and the same
    marginals.  Only the three audited B models are available in this artifact.
    """
    out: Dict[str, Tuple[float, float]] = {}
    if falsas_df is None or falsas_df.empty or "model" not in falsas_df.columns:
        return out
    for model, grp in falsas_df.groupby("model", sort=False):
        try:
            if {"TP", "FN", "FP"}.issubset(grp.columns) and grp[["TP", "FN", "FP"]].notna().all().all():
                tp = grp["TP"].astype(float).to_numpy()
                fn = grp["FN"].astype(float).to_numpy()
                fp = grp["FP"].astype(float).to_numpy()
            else:
                n_eval = (
                    grp["n_folds_evaluated"].astype(float).fillna(1.0).to_numpy()
                    if "n_folds_evaluated" in grp.columns
                    else np.ones(len(grp), dtype=float)
                )
                tp = grp["TP_mean"].astype(float).to_numpy() * n_eval
                fn = grp["FN_mean"].astype(float).to_numpy() * n_eval
                fp = grp["FP_mean"].astype(float).to_numpy() * n_eval
            row = tp + fn  # true class totals
            col = tp + fp  # predicted class totals
            total = float(row.sum())
            if total <= 0 or col.sum() <= 0:
                continue
            if abs(total - float(col.sum())) > 1e-3:
                # Rounding mismatch between means: normalise predicted marginals
                # to the same number of evaluated samples before computing metrics.
                col = col * (total / float(col.sum()))
            correct = float(tp.sum())
            p_o = correct / total
            p_e = float(np.dot(row, col)) / (total * total)
            kappa = (p_o - p_e) / (1.0 - p_e) if abs(1.0 - p_e) > 1e-12 else float("nan")
            num = correct * total - float(np.dot(row, col))
            den = math.sqrt(
                max(0.0, total * total - float(np.dot(col, col)))
                * max(0.0, total * total - float(np.dot(row, row)))
            )
            mcc = num / den if den > 1e-12 else float("nan")
            out[str(model)] = (float(kappa), float(mcc))
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[warn] no se pudieron calcular kappa/MCC para {model}: {exc}", file=sys.stderr)
    return out


def build_master_metrics(
    summary_df: Optional[pd.DataFrame],
    falsas_df: Optional[pd.DataFrame],
) -> Optional[pd.DataFrame]:
    """Enrich the K-Fold summary with inference, memory, kappa, MCC and parsimony."""
    if summary_df is None or summary_df.empty:
        return None
    df = summary_df.copy()
    if "system" not in df.columns:
        df["system"] = "-"
    df["system"] = df["system"].fillna("-").astype(str).replace({"": "-", "nan": "-", "None": "-"})
    df["family"] = df["family"].astype(str)
    kappa_mcc = compute_kappa_mcc(falsas_df)

    rows: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        family = str(row["family"])
        system = str(row["system"])
        display = _display_model(family, system)
        audit_key = display
        if audit_key not in kappa_mcc and system != "-":
            audit_key = f"{family} {system}"
        kappa_fb, mcc_fb = kappa_mcc.get(audit_key, (float("nan"), float("nan")))

        def val(col: str) -> float:
            if col not in row:
                return float("nan")
            try:
                return float(row[col])
            except (TypeError, ValueError):
                return float("nan")

        kappa_mean = val("kappa_mean")
        mcc_mean = val("mcc_mean")
        if not _is_finite(kappa_mean):
            kappa_mean = kappa_fb
        if not _is_finite(mcc_mean):
            mcc_mean = mcc_fb
        f1_mean = val("test_macro_f1_mean")
        params_mean = val("trainable_params_mean")
        rules_mean = val("active_rules_mean")
        is_rf = family == "Random Forest"
        is_dt = family == "Decision Tree"
        if is_rf:
            # Random Forest is an ensemble of 300 trees: leaves/nodes are not
            # active rules nor trainable parameters.
            rules_mean = float("nan")
            params_mean = float("nan")
        f1_per_100_params = (
            100.0 * f1_mean / params_mean
            if _is_finite(f1_mean) and _is_finite(params_mean) and params_mean > 0
            else float("nan")
        )
        f1_per_rule = (
            f1_mean / rules_mean
            if _is_finite(f1_mean) and _is_finite(rules_mean) and rules_mean > 0
            else float("nan")
        )
        rows.append(
            {
                "family": family,
                "system": system,
                "display": display,
                "model_key": f"{family} ({system})" if system != "-" else family,
                "n_runs": val("n_runs"),
                "test_accuracy_mean": val("test_accuracy_mean"),
                "test_accuracy_std": val("test_accuracy_std"),
                "test_macro_f1_mean": f1_mean,
                "test_macro_f1_std": val("test_macro_f1_std"),
                "val_macro_f1_mean": val("val_macro_f1_mean"),
                "val_macro_f1_std": val("val_macro_f1_std"),
                "active_rules_mean": rules_mean,
                "active_rules_std": val("active_rules_std"),
                "trainable_params_mean": params_mean,
                "trainable_params_std": val("trainable_params_std"),
                "uncovered_classes_mean": val("uncovered_classes_mean"),
                "inference_ms_mean": val("inference_ms_per_sample_mean"),
                "inference_ms_std": val("inference_ms_per_sample_std"),
                "memory_mb_mean": val("memory_mb_mean"),
                "memory_mb_std": val("memory_mb_std"),
                "kappa": kappa_mean,
                "kappa_std": val("kappa_std"),
                "mcc": mcc_mean,
                "mcc_std": val("mcc_std"),
                "f1_per_100_params": f1_per_100_params,
                "f1_per_active_rule": f1_per_rule,
                "is_rf": is_rf,
                "is_dt": is_dt,
                "rf_n_leaves_mean": val("n_leaves_total_mean"),
                "rf_n_nodes_mean": val("n_nodes_total_mean"),
            }
        )
    enriched = pd.DataFrame(rows)
    order = {(str(f), str(s)): i for i, (f, s) in enumerate(CANONICAL_MODELS)}
    enriched["_order"] = [
        order.get((str(r["family"]), str(r["system"])), 1000 + i)
        for i, (_, r) in enumerate(enriched.iterrows())
    ]
    enriched = enriched.sort_values("_order", kind="mergesort").drop(columns=["_order"]).reset_index(drop=True)
    return enriched


def _find_run(runs: Sequence[Dict[str, Any]], family: str) -> Optional[Dict[str, Any]]:
    for run in runs:
        if run.get("family") == family:
            return run
    return None


def _find_rule_ablation_run(runs: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for run in runs:
        if run.get("family") == "Rule Ablation":
            return run
        if "pruning_grids" in run or "mfs_comparison" in run:
            return run
    return None


def _load_confusion_matrix_hook(resolver: ArtifactResolver) -> Optional[np.ndarray]:
    path = resolver.find_hook("final_confusion_matrix", ".csv")
    if path is None:
        return None
    try:
        raw = pd.read_csv(path)
        # Support either a plain numeric 22x22 matrix or a first label column.
        if raw.shape[1] == 22 and raw.shape[0] == 22:
            return raw.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        candidate = raw.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        if candidate.shape == (22, 22):
            return candidate.to_numpy(dtype=float)
    except Exception as exc:
        print(f"[warn] hook de matriz de confusión inválido ({path}): {exc}", file=sys.stderr)
    return None


def reconstruct_confusion_matrix(
    resolver: ArtifactResolver,
    audit_df: Optional[pd.DataFrame],
    pairs_df: Optional[pd.DataFrame],
    crops: Sequence[str],
) -> Tuple[Optional[np.ndarray], str, int]:
    """Reconstruct the GA+ANFIS B 22x22 count matrix when no hook exists.

    Row totals are fixed by the balanced test partition (20 samples per crop per
    evaluated block); off-diagonal counts come from ``final_pares_confundidos_test``
    and diagonal counts fill the rest of each row.  Returns ``(matrix, source, n_blocks)``.
    """
    hook = _load_confusion_matrix_hook(resolver)
    if hook is not None and hook.shape == (len(crops), len(crops)):
        return hook, "hook", int(round(float(np.nansum(hook)) / max(1, len(crops) * 20)))

    if audit_df is None or pairs_df is None or audit_df.empty:
        return None, "missing", 0
    try:
        model_col = "model"
        aud = audit_df[audit_df[model_col].astype(str) == "GA+ANFIS B"].copy()
        if aud.empty:
            candidates = [m for m in audit_df[model_col].astype(str).unique() if "GA+ANFIS" in m]
            if not candidates:
                return None, "missing", 0
            aud = audit_df[audit_df[model_col].astype(str) == candidates[0]].copy()
        aud = aud.set_index("crop")
        n_blocks = int(round(float(aud["n_folds_evaluated"].iloc[0]))) if "n_folds_evaluated" in aud.columns else 1
        if n_blocks < 1:
            n_blocks = 1
        n = len(crops)
        cm = np.zeros((n, n), dtype=float)
        idx = {c: i for i, c in enumerate(crops)}
        for crop in crops:
            if crop not in aud.index:
                return None, "inconsistent", n_blocks
            # Each class has 20 test samples per fold; across n_blocks the row sum is 20*n_blocks.
            row_total = 20.0 * n_blocks
            cm[idx[crop], idx[crop]] = row_total  # temp diagonal; off-diagonals subtracted below
        if not pairs_df.empty:
            for _, row in pairs_df.iterrows():
                real = str(row.get("Cultivo_Real", row.get("real", "")))
                pred = str(row.get("Cultivo_Predicho", row.get("pred", "")))
                if real not in idx or pred not in idx or real == pred:
                    continue
                count = float(row.get("Conteo_Fallas", row.get("count", 0)))
                cm[idx[real], idx[pred]] += count
        for crop in crops:
            i = idx[crop]
            offdiag = cm[i].sum() - cm[i, i]
            diag = 20.0 * n_blocks - offdiag
            if diag < -1e-6:
                return None, "inconsistent", n_blocks
            cm[i, i] = max(0.0, diag)
        expected_total = 20.0 * n_blocks * n
        if abs(cm.sum() - expected_total) > max(1.0, 0.02 * expected_total):
            return None, "inconsistent", n_blocks
        return cm, "reconstructed", n_blocks
    except Exception as exc:
        print(f"[warn] no se pudo reconstruir la matriz de confusión: {exc}", file=sys.stderr)
        return None, "inconsistent", 0


def _extract_mask_records(obj: Any, out: List[Dict[str, Any]], inherited: Optional[Dict[str, Any]] = None) -> None:
    """Recursively find entries carrying a rule mask across possible hook schemas."""
    inherited = dict(inherited or {})
    mask_keys = ("mask", "rule_mask", "best_mask", "active_mask")
    if isinstance(obj, list):
        if obj and all(isinstance(x, (int, float, bool, np.integer, np.floating)) for x in obj):
            return
        # A list of dicts where each dict is one record.
        for item in obj:
            if isinstance(item, dict):
                _extract_mask_records(item, out, inherited)
            else:
                _extract_mask_records(item, out, inherited)
        return
    if isinstance(obj, dict):
        ctx = dict(inherited)
        for key in ("system", "model_key", "model", "family"):
            if key in obj:
                ctx[key] = obj[key]
        for key in ("seed", "fold"):
            if key in obj:
                ctx[key] = obj[key]
        mask_present = next((k for k in mask_keys if k in obj and isinstance(obj[k], list)), None)
        if mask_present is not None:
            rec = dict(ctx)
            rec["mask"] = obj[mask_present]
            rec["source_key"] = mask_present
            out.append(rec)
            return
        for key, value in obj.items():
            child_ctx = dict(ctx)
            if isinstance(key, str) and re.search(r"\(([ABC])\)", key):
                m = re.search(r"\(([ABC])\)", key)
                if m:
                    child_ctx["system"] = m.group(1)
            if isinstance(key, str) and key in ("A", "B", "C") and "system" not in child_ctx:
                child_ctx["system"] = key
            _extract_mask_records(value, out, child_ctx)


def load_pruning_stability_masks(resolver: ArtifactResolver) -> Tuple[pd.DataFrame, str]:
    """Load multi-seed rule masks from an explicit hook or best_chromosomes JSON.

    Returns a long DataFrame with columns ``system, seed, fold, rule_idx, active``
    and a human-readable source description.
    """
    records: List[Dict[str, Any]] = []
    source = "missing"

    hook_csv = resolver.find_hook("final_pruning_stability", ".csv")
    if hook_csv is not None:
        raw = _read_csv_optional(hook_csv)
        if raw is not None and not raw.empty:
            cols = {c.lower(): c for c in raw.columns}
            sys_col = cols.get("system") or cols.get("model_key") or cols.get("model")
            seed_col = cols.get("seed")
            fold_col = cols.get("fold")
            active_col = cols.get("active") or cols.get("is_active") or cols.get("mask")
            if sys_col and seed_col and active_col:
                if "rule_id" in cols or "rule_idx" in cols or "rule" in cols:
                    rule_col = cols.get("rule_id") or cols.get("rule_idx") or cols.get("rule")
                    for _, r in raw.iterrows():
                        system = str(r[sys_col])
                        m_sys = re.search(r"([ABC])$", system)
                        system = m_sys.group(1) if m_sys else system
                        try:
                            records.append(
                                {
                                    "system": system,
                                    "seed": int(float(r[seed_col])),
                                    "fold": int(float(r[fold_col])) if fold_col else 0,
                                    "rule_idx": int(float(r[rule_col])) - 1 if int(float(r[rule_col])) >= 1 else int(float(r[rule_col])),
                                    "active": int(float(r[active_col]) > 0.5),
                                }
                            )
                        except Exception:
                            continue
                    if records:
                        source = str(hook_csv)
                elif "mask" in raw.columns:
                    for _, r in raw.iterrows():
                        system = str(r[sys_col])
                        m_sys = re.search(r"([ABC])$", system)
                        system = m_sys.group(1) if m_sys else system
                        mask = r["mask"]
                        if isinstance(mask, str):
                            try:
                                mask = json.loads(mask)
                            except Exception:
                                continue
                        if isinstance(mask, (list, tuple)) or hasattr(mask, "__len__"):
                            for idx, val in enumerate(mask):
                                records.append(
                                    {
                                        "system": system,
                                        "seed": int(float(r[seed_col])),
                                        "fold": int(float(r[fold_col])) if fold_col else 0,
                                        "rule_idx": idx,
                                        "active": int(float(val) > 0.5),
                                    }
                                )
                    if records:
                        source = str(hook_csv)

    if not records:
        hook_json = resolver.find_hook("final_pruning_stability", ".json")
        if hook_json is not None:
            try:
                obj = json.loads(hook_json.read_text(encoding="utf-8"))
                found: List[Dict[str, Any]] = []
                _extract_mask_records(obj, found)
                for entry in found:
                    system = str(entry.get("system", entry.get("model_key", "")))
                    if "model_key" in entry and "system" not in entry:
                        m_sys = re.search(r"\(([ABC])\)", system)
                        if m_sys:
                            system = m_sys.group(1)
                    m_sys = re.search(r"([ABC])$", system)
                    if m_sys:
                        system = m_sys.group(1)
                    if system not in ("A", "B", "C"):
                        continue
                    mask = entry.get("mask", [])
                    try:
                        seed = int(entry.get("seed", 0))
                        fold = int(entry.get("fold", 0) or 0)
                    except Exception:
                        seed, fold = 0, 0
                    for idx, val in enumerate(mask):
                        try:
                            records.append(
                                {
                                    "system": system,
                                    "seed": seed,
                                    "fold": fold,
                                    "rule_idx": idx,
                                    "active": int(float(val) > 0.5),
                                }
                            )
                        except Exception:
                            continue
                if records:
                    source = str(hook_json)
            except Exception as exc:
                print(f"[warn] hook JSON de estabilidad inválido ({hook_json}): {exc}", file=sys.stderr)

    if not records:
        best_path = resolver.find_best_chromosomes()
        if best_path is not None:
            try:
                obj = json.loads(best_path.read_text(encoding="utf-8"))
                found = []
                _extract_mask_records(obj, found)
                temp_records: List[Dict[str, Any]] = []
                for entry in found:
                    system = str(entry.get("system", entry.get("model_key", "")))
                    m_sys = re.search(r"\(([ABC])\)", system)
                    if m_sys:
                        system = m_sys.group(1)
                    if system not in ("A", "B", "C"):
                        continue
                    mask = entry.get("mask", [])
                    seed = int(entry.get("seed", 0) or 0)
                    fold = int(entry.get("fold", 0) or 0)
                    for idx, val in enumerate(mask):
                        temp_records.append(
                            {
                                "system": system,
                                "seed": seed,
                                "fold": fold,
                                "rule_idx": idx,
                                "active": int(float(val) > 0.5),
                            }
                        )
                if temp_records:
                    records = temp_records
                    source = f"{best_path} (una sola semilla por sistema)"
            except Exception:
                pass

    if not records:
        return pd.DataFrame(columns=["system", "seed", "fold", "rule_idx", "active"]), source
    df = pd.DataFrame(records)
    return df, source


def load_calibration_hook(
    resolver: ArtifactResolver,
) -> Tuple[Optional[Dict[str, Dict[str, Any]]], str]:
    """Load per-sample probabilities and compute ECE/Brier per model.

    Supported schemas:
      * wide: ``model, y_true, prob_<class>...`` (recommended, multiclass Brier);
      * long: ``model, y_true, y_pred, prob`` (top-label ECE and confidence Brier).
    """
    path = resolver.find_hook("final_calibration", ".csv")
    if path is None:
        return None, "missing"
    df = _read_csv_optional(path)
    if df is None or df.empty:
        return None, f"{path} (vacío o ilegible)"
    lower = {str(c).lower(): c for c in df.columns}
    model_col = lower.get("model") or lower.get("model_key") or lower.get("family")
    y_col = lower.get("y_true") or lower.get("true") or lower.get("label") or lower.get("y")
    if model_col is None or y_col is None:
        print(f"[warn] hook de calibración sin columnas model/y_true: {path}", file=sys.stderr)
        return None, f"{path} (esquema inválido)"

    prob_cols = [
        c
        for c in df.columns
        if str(c).lower().startswith("prob_") or str(c).lower().startswith("p_")
    ]
    prob_col = lower.get("prob") or lower.get("confidence") or lower.get("max_prob") or lower.get("probability")
    pred_col = lower.get("y_pred") or lower.get("pred") or lower.get("prediction") or lower.get("y_hat")
    results: Dict[str, Dict[str, Any]] = {}
    for model, grp in df.groupby(model_col, sort=False):
        try:
            y = grp[y_col].to_numpy()
            if prob_cols:
                # Encode labels to the class columns' numeric suffix order.
                classes = []
                pmat = []
                for c in prob_cols:
                    name = re.sub(r"^(?:prob_|p_)", "", str(c), flags=re.IGNORECASE)
                    classes.append(c)
                    pmat.append(grp[c].astype(float).to_numpy())
                pmat = np.vstack(pmat).T
                pmat = pmat / np.maximum(pmat.sum(axis=1, keepdims=True), 1e-12)
                conf = pmat.max(axis=1)
                pred_idx = pmat.argmax(axis=1)
                # Try to map y_true to class column label if it is categorical.
                class_names = [re.sub(r"^(?:prob_|p_)", "", str(c), flags=re.IGNORECASE) for c in classes]
                if set(map(str, pd.unique(y))).issubset(set(class_names)):
                    name_to_idx = {n: i for i, n in enumerate(class_names)}
                    y_idx = np.array([name_to_idx[str(v)] for v in y], dtype=int)
                else:
                    # assume y_true already integer-indexed (0..C-1)
                    y_idx = np.asarray(y, dtype=int)
                    if y_idx.min() < 0 or y_idx.max() >= len(class_names):
                        raise ValueError("y_true fuera de rango para columnas de probabilidad")
                correct = (pred_idx == y_idx).astype(float)
                onehot = np.zeros_like(pmat)
                onehot[np.arange(len(y_idx)), y_idx] = 1.0
                brier = float(np.mean(np.sum((pmat - onehot) ** 2, axis=1)))
                results[str(model)] = {
                    "confidence": conf,
                    "correct": correct,
                    "brier": brier,
                    "n": int(len(y_idx)),
                    "scheme": "multiclase",
                }
            elif prob_col is not None:
                conf_raw = grp[prob_col].astype(float).to_numpy()
                if pred_col is not None:
                    pred = grp[pred_col].to_numpy()
                    correct = (pred.astype(str) == y.astype(str)).astype(float)
                    conf = np.clip(conf_raw, 0.0, 1.0)
                    brier = float(np.mean((conf - correct) ** 2))
                else:
                    # binary probability for positive class
                    y_num = np.asarray(y, dtype=float)
                    if set(np.unique(y_num)).issubset({0.0, 1.0}):
                        pred = (conf_raw >= 0.5).astype(float)
                        correct = (pred == y_num).astype(float)
                        conf = np.maximum(conf_raw, 1.0 - conf_raw)
                        brier = float(np.mean((conf_raw - y_num) ** 2))
                    else:
                        continue
                results[str(model)] = {
                    "confidence": conf,
                    "correct": correct,
                    "brier": brier,
                    "n": int(len(y)),
                    "scheme": "confianza",
                }
        except Exception as exc:
            print(f"[warn] no se pudo procesar calibración para {model}: {exc}", file=sys.stderr)
    if not results:
        return None, f"{path} (sin probabilidades válidas)"
    return results, str(path)


def compute_ece(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error with equal-width bins over [0, 1]."""
    conf = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    y = np.asarray(correct, dtype=float)
    if len(conf) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(conf)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(float(np.mean(y[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def reliability_curve(confidence: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    conf = np.clip(np.asarray(confidence, dtype=float), 0.0, 1.0)
    y = np.asarray(correct, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    xs, ys, ns = [], [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf >= lo) & (conf <= hi) if i == n_bins - 1 else (conf >= lo) & (conf < hi)
        if np.any(mask):
            xs.append(float(np.mean(conf[mask])))
            ys.append(float(np.mean(y[mask])))
            ns.append(int(mask.sum()))
    return np.asarray(xs), np.asarray(ys), np.asarray(ns)


def _canonical_from_by_fold(row: pd.Series) -> Tuple[str, str]:
    family = str(row.get("family", "")).strip()
    system = str(row.get("system", "")).strip() if "system" in row else ""
    if family and family != "nan":
        if system in ("", "nan", "-", "None"):
            system = "-"
        return family, system
    key = str(row.get("model_key", ""))
    m = re.match(r"^(.+?) \(([ABC])\)$", key)
    if m:
        return m.group(1), m.group(2)
    if key.startswith("Decision Tree"):
        return "Decision Tree", "-"
    return key, "-"


def plot_fig01_kfold_boxplot(
    by_fold_df: Optional[pd.DataFrame],
    master_df: Optional[pd.DataFrame],
    out_base: Path,
) -> List[Path]:
    order = {(f, s): i for i, (f, s) in enumerate(CANONICAL_MODELS)}
    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    _clean_axes(ax, "y")

    used_boxplot = False
    if by_fold_df is not None and not by_fold_df.empty and "test_macro_f1" in by_fold_df.columns:
        work = by_fold_df.copy()
        canon = work.apply(_canonical_from_by_fold, axis=1)
        work["_family"] = [c[0] for c in canon]
        work["_system"] = [c[1] for c in canon]
        work["_order"] = [order.get((f, s), 100 + i) for i, (f, s) in enumerate(canon)]
        work["test_macro_f1"] = pd.to_numeric(work["test_macro_f1"], errors="coerce")
        work = work.dropna(subset=["test_macro_f1"])
        groups: List[Tuple[str, str, np.ndarray]] = []
        for (fam, sys), grp in work.groupby(["_family", "_system"], sort=False):
            key = (str(fam), str(sys))
            vals = grp["test_macro_f1"].astype(float).to_numpy()
            if len(vals):
                groups.append((str(fam), str(sys), vals))
        groups.sort(key=lambda g: order.get((g[0], g[1]), 100))
        if groups:
            used_boxplot = True
            positions = np.arange(1, len(groups) + 1)
            rng = np.random.default_rng(7)
            bp = ax.boxplot(
                [g[2] for g in groups],
                positions=positions,
                widths=0.58,
                patch_artist=True,
                showfliers=False,
                medianprops={"color": "#222222", "linewidth": 1.1},
                whiskerprops={"color": "#555555", "linewidth": 0.9},
                capprops={"color": "#555555", "linewidth": 0.9},
                boxprops={"linewidth": 0.9, "edgecolor": "#555555"},
            )
            for patch, (fam, _, _) in zip(bp["boxes"], groups):
                patch.set_facecolor(_model_color(fam))
                patch.set_alpha(0.32)
            for pos, (fam, _, vals) in zip(positions, groups):
                jitter = rng.uniform(-0.17, 0.17, size=len(vals))
                ax.scatter(
                    pos + jitter,
                    vals,
                    s=14,
                    color=_model_color(fam),
                    alpha=0.72,
                    edgecolor="none",
                    zorder=3,
                )
            ax.set_xticks(positions)
            ax.set_xticklabels(
                [_display_model(fam, sys) for fam, sys, _ in groups],
                rotation=48,
                ha="right",
                rotation_mode="anchor",
            )
            n_blocks = sorted({len(g[2]) for g in groups})
            n_txt = str(n_blocks[0]) if len(n_blocks) == 1 else f"{min(n_blocks)}–{max(n_blocks)}"
            ax.text(
                0.99,
                0.97,
                f"n = {n_txt} bloques fold×semilla por modelo",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                color="#555555",
            )

    if not used_boxplot:
        if master_df is None or master_df.empty:
            plt.close(fig)
            return _empty_placeholder(
                out_base,
                "K-Fold: Macro F1 por modelo",
                [
                    "No se encontraron artefactos K-Fold legibles",
                    "(final_kfold_results_by_fold*.csv ni final_summary_mean_std*.csv).",
                    "Datos: n/d",
                ],
            )
        x = np.arange(len(master_df))
        means = master_df["test_macro_f1_mean"].astype(float).to_numpy()
        stds = master_df["test_macro_f1_std"].astype(float).to_numpy()
        valid = np.isfinite(means)
        ax.errorbar(
            x[valid],
            means[valid],
            yerr=np.nan_to_num(stds[valid], nan=0.0),
            fmt="none",
            ecolor="#555555",
            elinewidth=1.0,
            capsize=2.5,
            zorder=2,
        )
        for i, (_, row) in enumerate(master_df.iterrows()):
            if _is_finite(row.get("test_macro_f1_mean")):
                ax.scatter(
                    [i],
                    [float(row["test_macro_f1_mean"])],
                    s=42,
                    color=_model_color(str(row.get("family", ""))),
                    edgecolor="white",
                    linewidth=0.6,
                    zorder=3,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(master_df["display"].tolist(), rotation=48, ha="right", rotation_mode="anchor")
        n_runs = sorted({int(v) for v in master_df["n_runs"].dropna().astype(int).tolist()})
        if n_runs:
            ax.text(
                0.99,
                0.97,
                f"n = {n_runs[0]} runs/modelo (media ± std)",
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=7.8,
                color="#555555",
            )

    ax.set_ylabel("Macro F1 (Test)")
    ax.set_xlabel("Modelo")
    ax.set_ylim(bottom=min(0.5, float(np.nanmin(ax.get_ylim()))), top=min(1.03, float(np.nanmax(ax.get_ylim())) + 0.015))
    fig.tight_layout()
    return _save_figure(fig, out_base)


def plot_fig02_pareto_front(pareto_df: Optional[pd.DataFrame], out_base: Path) -> List[Path]:
    if pareto_df is None or pareto_df.empty:
        return _empty_placeholder(
            out_base,
            "Frente de Pareto A/B/C",
            [
                "No se encontró final_pareto_front*.csv",
                "Eje Y requerido: Macro F1 (Validation), seed=10, fold=1",
                "Datos: n/d",
            ],
        )
    df = pareto_df.copy()
    for col in ("active_rules", "val_macro_f1", "test_macro_f1", "pareto_optimal"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce") if col != "pareto_optimal" else df[col]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    _clean_axes(ax, "both")

    systems = [s for s in ("A", "B", "C") if s in df["system"].astype(str).unique()]
    for system in systems:
        group = df[df["system"].astype(str) == system].copy()
        group = group.sort_values("active_rules")
        color = SYSTEM_COLORS.get(system, OKABE["gray"])
        ax.plot(
            group["active_rules"],
            group["val_macro_f1"],
            color=color,
            linewidth=1.2,
            alpha=0.45,
            zorder=1,
        )
        ax.scatter(
            group["active_rules"],
            group["val_macro_f1"],
            s=58,
            marker=SYSTEM_MARKERS.get(system, "o"),
            color=color,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.6,
            label=f"Sistema {system}",
            zorder=2,
        )
        if "pareto_optimal" in group.columns:
            opt = group[group["pareto_optimal"].astype(str).str.lower().isin(["true", "1", "yes"])]
            if not opt.empty:
                ax.scatter(
                    opt["active_rules"],
                    opt["val_macro_f1"],
                    s=118,
                    marker="*",
                    facecolor="none",
                    edgecolor="#111111",
                    linewidth=0.9,
                    zorder=4,
                )
                if "weights" in opt.columns:
                    for _, row in opt.iterrows():
                        ax.annotate(
                            str(row["weights"]),
                            xy=(row["active_rules"], row["val_macro_f1"]),
                            xytext=(4, 4),
                            textcoords="offset points",
                            fontsize=6.3,
                            color="#333333",
                        )

    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="*", color="none", markerfacecolor="none", markeredgecolor="#111111", markersize=10, label="Pareto óptimo"))
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92, fontsize=7.8)

    seeds = sorted({int(v) for v in pd.to_numeric(df.get("seed"), errors="coerce").dropna().tolist()}) if "seed" in df else []
    folds = sorted({int(v) for v in pd.to_numeric(df.get("fold"), errors="coerce").dropna().tolist()}) if "fold" in df else []
    seed_txt = ",".join(map(str, seeds)) if seeds else "n/d"
    fold_txt = ",".join(map(str, folds)) if folds else "n/d"
    ax.text(
        0.02,
        0.97,
        f"Seed={seed_txt} · Fold={fold_txt} · {len(df)} puntos A/B/C",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.6,
        color="#555555",
    )
    ax.set_xlabel("Reglas activas")
    ax.set_ylabel("Macro F1 (Validation)")
    fig.tight_layout()
    return _save_figure(fig, out_base)


def plot_fig03_class_coverage(
    coverage_run: Optional[Dict[str, Any]],
    crops: Sequence[str],
    out_base: Path,
) -> List[Path]:
    if coverage_run is None:
        return _empty_placeholder(
            out_base,
            "Cobertura de clases: estudio de caso",
            [
                "No se encontró el run Coverage Ablation en final_runs_*.json",
                "Fuente esperada: Avance 2 (seed=42, fold=0), partición fija",
                "Datos: n/d",
            ],
        )
    try:
        active_before = np.asarray(coverage_run.get("active_before", []), dtype=float)
        active_after = np.asarray(coverage_run.get("active_after", []), dtype=float)
        f1_before = np.asarray(coverage_run.get("f1_before", []), dtype=float)
        f1_after = np.asarray(coverage_run.get("f1_after", []), dtype=float)
    except Exception:
        active_before = np.asarray([], dtype=float)
    n = len(active_before)
    if n == 0 or len(active_after) != n or len(f1_before) != n or len(f1_after) != n:
        return _empty_placeholder(
            out_base,
            "Cobertura de clases: estudio de caso",
            [
                "El run Coverage Ablation no contiene vectores active_before/after y f1_before/after",
                "válidos y consistentes (Datos: n/d).",
            ],
        )
    labels = list(crops[:n]) if len(crops) >= n else [f"cultivo_{i}" for i in range(n)]
    recovered = [labels[i] for i in range(n) if active_before[i] <= 0 < active_after[i]]
    changed = (active_before != active_after) | (np.abs(f1_before - f1_after) > 1e-9)
    recovered_idx = {i for i in range(n) if active_before[i] <= 0 < active_after[i]}

    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(9.8, 5.8),
        sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.15]},
    )
    _clean_axes(ax1, "y")
    _clean_axes(ax2, "y")
    x = np.arange(n)

    for i in range(n):
        if active_before[i] != active_after[i]:
            ax1.plot([i, i], [active_before[i], active_after[i]], color=OKABE["orange"], linewidth=1.1, alpha=0.65, zorder=1)
    ax1.scatter(x, active_before, s=40, facecolor="white", edgecolor="#555555", linewidth=1.0, marker="o", label="Antes", zorder=3)
    ax1.scatter(
        x,
        active_after,
        s=40,
        facecolor=OKABE["blue"],
        edgecolor="white",
        linewidth=0.6,
        marker="o",
        label="Después",
        zorder=4,
    )
    ax1.set_ylabel("Reglas activas\npor cultivo")

    for i in range(n):
        color_line = OKABE["orange"] if i in recovered_idx else "#B0B0B0"
        ax2.plot([i, i], [f1_before[i], f1_after[i]], color=color_line, linewidth=1.0, alpha=0.7, zorder=1)
    ax2.scatter(x, f1_before, s=34, facecolor="white", edgecolor="#777777", linewidth=0.9, zorder=2)
    ax2.scatter(
        x,
        f1_after,
        s=34,
        facecolor=OKABE["blue"],
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    ax2.set_ylabel("Macro F1 por cultivo")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=62, ha="right", rotation_mode="anchor", fontsize=7.4)
    for tick, idx in zip(ax2.get_xticklabels(), x):
        if idx in recovered_idx:
            tick.set_color(OKABE["vermillion"])
            tick.set_fontweight("bold")

    macro_before = coverage_run.get("macro_f1_before")
    macro_after = coverage_run.get("macro_f1_after")
    unc_before = coverage_run.get("uncovered_before")
    unc_after = coverage_run.get("uncovered_after")
    seed = coverage_run.get("seed")
    fold = coverage_run.get("fold")
    summary_txt = (
        f"Macro F1: {_fmt_num(macro_before, 4)} → {_fmt_num(macro_after, 4)}   |   "
        f"sin cobertura: {_fmt_int(unc_before)} → {_fmt_int(unc_after)}\n"
        f"Partición fija Avance 2 · seed={seed if seed is not None else 'n/d'}, "
        f"fold={fold if fold is not None else 'n/d'} (no K-Fold)"
    )
    if recovered:
        summary_txt += "\nRecuperadas: " + ", ".join(recovered)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper right",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        bbox_to_anchor=(0.995, 0.998),
        fontsize=7.8,
    )
    fig.text(
        0.005,
        0.998,
        summary_txt,
        ha="left",
        va="top",
        fontsize=7.5,
        color="#333333",
        linespacing=1.35,
        bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.94},
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.915], h_pad=0.7)
    return _save_figure(fig, out_base)


def plot_fig04_rule_pruning_heatmap(
    rule_run: Optional[Dict[str, Any]],
    crops: Sequence[str],
    out_base: Path,
) -> List[Path]:
    grids = (rule_run or {}).get("pruning_grids", {}) if isinstance(rule_run, dict) else {}
    systems = [s for s in ("A", "B", "C") if s in grids]
    if not systems:
        return _empty_placeholder(
            out_base,
            "Poda selectiva de reglas (22 × K)",
            [
                "No se encontró pruning_grids en el run Rule Ablation & Diagnostics",
                "Fuente esperada: seed=10, fold=1 (referencia)",
                "Datos: n/d",
            ],
        )
    n_crops = len(crops)
    matrices: Dict[str, np.ndarray] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for system in systems:
        entry = grids[system]
        mask = np.asarray(entry.get("mask", []), dtype=float)
        rule_classes = np.asarray(entry.get("rule_classes", []), dtype=int)
        num_terms = int(entry.get("num_terms", max(1, len(mask) // max(1, n_crops))))
        if len(mask) != len(rule_classes) or len(mask) == 0:
            continue
        mat = np.full((n_crops, num_terms), np.nan, dtype=float)
        counters = [0] * n_crops
        for cls_val, active_val in zip(rule_classes, mask):
            cls_idx = int(cls_val)
            if 0 <= cls_idx < n_crops:
                col = counters[cls_idx]
                if col < num_terms:
                    mat[cls_idx, col] = 1.0 if active_val > 0.5 else 0.0
                counters[cls_idx] += 1
        matrices[system] = np.nan_to_num(mat, nan=0.0)
        meta[system] = {
            "K": num_terms,
            "active": int(entry.get("active_rules", np.sum(mat))),
            "total": int(entry.get("total_rules", mat.size)),
        }
    systems = [s for s in systems if s in matrices]
    if not systems:
        return _empty_placeholder(
            out_base,
            "Poda selectiva de reglas (22 × K)",
            ["pruning_grids está vacío o tiene longitudes inconsistentes.", "Datos: n/d"],
        )

    widths = [meta[s]["K"] for s in systems]
    fig = plt.figure(figsize=(10.8, 6.5))
    n_sys = len(systems)
    gs = fig.add_gridspec(1, n_sys + 1, width_ratios=widths + [0.35], wspace=0.10)
    axes_list: List[plt.Axes] = []
    for i in range(n_sys):
        ax = fig.add_subplot(gs[0, i], sharey=axes_list[0] if axes_list else None)
        axes_list.append(ax)
    cax = fig.add_subplot(gs[0, n_sys])
    cmap = ListedColormap(["#ECECEC", OKABE["blue"]])
    im = None
    for idx, (ax, system) in enumerate(zip(axes_list, systems)):
        mat = matrices[system]
        im = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0, vmax=1)
        k = meta[system]["K"]
        ax.set_xticks(np.arange(k))
        ax.set_xticklabels([f"$T_{{{j+1}}}$" for j in range(k)], fontsize=7.8)
        ax.set_xlabel("Término / prototipo")
        ax.set_title(
            f"Sistema {system} (K={k})\n{meta[system]['active']}/{meta[system]['total']} activas",
            fontsize=9.2,
        )
        ax.set_yticks(np.arange(n_crops))
        if idx == 0:
            ax.set_yticklabels(list(crops[:n_crops]), fontsize=6.8)
        else:
            ax.tick_params(labelleft=False)
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, n_crops, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    if im is not None:
        cbar = fig.colorbar(im, cax=cax, ticks=[0, 1])
        cbar.ax.set_yticklabels(["Podada", "Activa"], fontsize=7.6)
        cbar.outline.set_visible(False)

    seed, fold = _parse_seed_fold_from_run_key(rule_run or {})
    ref_bits = []
    if seed is not None:
        ref_bits.append(f"seed={seed}")
    if fold is not None:
        ref_bits.append(f"fold={fold}")
    if ref_bits:
        fig.text(0.99, 0.01, "Referencia: " + ", ".join(ref_bits), ha="right", va="bottom", fontsize=7.2, color="#555555")
    fig.subplots_adjust(left=0.065, right=0.955, top=0.90, bottom=0.14)
    return _save_figure(fig, out_base)


def plot_fig05_rule_ablation(ablation_df: Optional[pd.DataFrame], out_base: Path) -> List[Path]:
    if ablation_df is None or ablation_df.empty or "delta_f1" not in ablation_df.columns:
        return _empty_placeholder(
            out_base,
            "Importancia por ablación leave-one-rule-out",
            [
                "No se encontró final_rule_ablation_report*.csv",
                "Fuente esperada: GA+ANFIS A/B/C, seed=10, fold=1",
                "Datos: n/d",
            ],
        )
    df = ablation_df.copy()
    df["delta_f1"] = pd.to_numeric(df["delta_f1"], errors="coerce")
    df = df.dropna(subset=["delta_f1"])
    systems = [s for s in ("A", "B", "C") if s in df["system"].astype(str).unique()]
    if not systems:
        return _empty_placeholder(
            out_base,
            "Importancia por ablación leave-one-rule-out",
            ["El CSV no contiene sistemas A/B/C con delta_f1 válido.", "Datos: n/d"],
        )

    fig, axes = plt.subplots(len(systems), 1, figsize=(8.8, 3.0 * len(systems) + 0.9), sharex=True, squeeze=False)
    axes_flat = axes.ravel()
    top_n = 12
    global_max = float(np.nanmax(np.abs(df["delta_f1"].to_numpy()))) if len(df) else 1.0
    for ax, system in zip(axes_flat, systems):
        _clean_axes(ax, "x")
        sub = df[df["system"].astype(str) == system].copy()
        total_rules = len(sub)
        max_delta = float(sub["delta_f1"].max()) if len(sub) else float("nan")
        top = sub.sort_values(["delta_f1", "mean_firing_weight"], ascending=[False, False]).head(top_n).iloc[::-1]
        y = np.arange(len(top))
        colors = [CATEGORY_COLORS.get(str(c), OKABE["gray"]) for c in top.get("impact_category", pd.Series([""] * len(top)))]
        ax.barh(y, top["delta_f1"].to_numpy(dtype=float), color=colors, height=0.72, alpha=0.92, edgecolor="white", linewidth=0.5)
        ax.axvline(0.0, color="#444444", linewidth=0.8)
        labels = []
        for _, row in top.iterrows():
            rid = row.get("rule_id", "")
            crop = row.get("crop", "")
            labels.append(f"R{rid} · {crop}")
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7.0)
        cat_counts = sub.get("impact_category", pd.Series(dtype=str)).astype(str).value_counts().to_dict()
        cat_txt = " · ".join(f"{c}: {cat_counts.get(c, 0)}" for c in CATEGORY_ORDER)
        ax.set_title(
            f"Sistema {system} — {total_rules} reglas; máx. ΔF1 = {max_delta:.4f}   ({cat_txt}; se muestran {len(top)})",
            fontsize=8.8,
            loc="left",
        )
        max_x = max(global_max, 1e-6) * 1.18
        ax.set_xlim(min(0.0, float(np.nanmin(top["delta_f1"])) - 0.004), max_x)
        for yi, val in zip(y, top["delta_f1"].to_numpy(dtype=float)):
            ha = "left" if val >= 0 else "right"
            offset = max_x * 0.01 if val >= 0 else -max_x * 0.01
            ax.text(val + offset, yi, f"{val:.3f}", va="center", ha=ha, fontsize=6.3, color="#333333")
    axes_flat[-1].set_xlabel("Δ Macro F1 (Validación) al eliminar la regla")
    handles = [Patch(facecolor=CATEGORY_COLORS[c], label=c) for c in CATEGORY_ORDER]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8.0)
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.965])
    return _save_figure(fig, out_base)


def _mfs_array(raw: Any, k_terms: int) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(raw, dtype=float)
    except Exception:
        return None
    if arr.ndim != 2:
        return None
    if arr.shape[1] == k_terms and arr.shape[0] == len(FEATURE_COLS):
        return arr
    if arr.shape[0] == k_terms and arr.shape[1] == len(FEATURE_COLS):
        return arr.T
    if arr.shape[1] == k_terms:
        return arr
    if arr.shape[0] == k_terms:
        return arr.T
    return None


def plot_fig06_mfs_reconfiguration(
    rule_run: Optional[Dict[str, Any]],
    out_base: Path,
) -> List[Path]:
    mfs_comp = (rule_run or {}).get("mfs_comparison", {}) if isinstance(rule_run, dict) else {}
    systems = [s for s in ("A", "B", "C") if s in mfs_comp]
    if not systems:
        return _empty_placeholder(
            out_base,
            "Reconfiguración asimétrica de funciones de membresía",
            [
                "No se encontró mfs_comparison en el run Rule Ablation & Diagnostics",
                "Fuente esperada: seed=10, fold=1 (referencia)",
                "Datos: n/d",
            ],
        )
    features = ["N", "P", "humidity", "rainfall"]
    term_palette = [
        OKABE["blue"],
        OKABE["orange"],
        OKABE["green"],
        OKABE["vermillion"],
        OKABE["purple"],
        OKABE["sky"],
        OKABE["black"],
    ]
    fig, axes = plt.subplots(
        len(systems),
        len(features),
        figsize=(10.9, 2.45 * len(systems) + 0.7),
        squeeze=False,
        sharex="col",
    )
    any_valid = False
    for row_i, system in enumerate(systems):
        entry = mfs_comp[system]
        try:
            k_terms = int(entry.get("num_terms", len(SYSTEM_MF_LABELS.get(system, []))))
            c_init = _mfs_array(entry.get("init_centers"), k_terms)
            s_init = _mfs_array(entry.get("init_sigmas"), k_terms)
            c_opt = _mfs_array(entry.get("opt_centers"), k_terms)
            s_opt = _mfs_array(entry.get("opt_sigmas"), k_terms)
        except Exception:
            c_init = s_init = c_opt = s_opt = None
        if any(a is None for a in (c_init, s_init, c_opt, s_opt)):
            for ax in axes[row_i, :]:
                ax.axis("off")
                ax.text(0.5, 0.5, f"Sistema {system}: datos MFs incompletos", ha="center", va="center", transform=ax.transAxes)
            continue
        any_valid = True
        for col_i, feat in enumerate(features):
            ax = axes[row_i, col_i]
            _clean_axes(ax, "y")
            f_idx = FEATURE_COLS.index(feat)
            u_min, u_max = UNIVERSES[feat]
            xs = np.linspace(u_min, u_max, 240)
            for t in range(k_terms):
                color = term_palette[t % len(term_palette)]
                mu_init = np.exp(-0.5 * ((xs - c_init[f_idx, t]) / max(1e-6, s_init[f_idx, t])) ** 2)
                mu_opt = np.exp(-0.5 * ((xs - c_opt[f_idx, t]) / max(1e-6, s_opt[f_idx, t])) ** 2)
                ax.plot(xs, mu_init, linestyle="--", linewidth=0.95, color="#9A9A9A", alpha=0.42)
                ax.plot(xs, mu_opt, linestyle="-", linewidth=1.65, color=color, alpha=0.92)
            ax.set_xlim(u_min, u_max)
            ax.set_ylim(-0.05, 1.08)
            if row_i == 0:
                ax.set_title(FEATURE_LABELS_ES.get(feat, feat), fontsize=9.4)
            if col_i == 0:
                ax.set_ylabel(f"Sistema {system}\n$\\mu(x)$", fontsize=8.8)
            if row_i == len(systems) - 1:
                ax.set_xlabel("Valor físico")
    if not any_valid:
        plt.close(fig)
        return _empty_placeholder(
            out_base,
            "Reconfiguración asimétrica de funciones de membresía",
            ["Los centros/sigmas de mfs_comparison no tienen la forma esperada.", "Datos: n/d"],
        )
    handles = [
        Line2D([0], [0], color="#9A9A9A", linestyle="--", linewidth=1.1, label="MF uniforme inicial"),
        Line2D([0], [0], color=OKABE["blue"], linewidth=1.8, label="MF reconfigurada por PyGAD (color = término)"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=8.0)
    seed, fold = _parse_seed_fold_from_run_key(rule_run or {})
    ref_bits = []
    if seed is not None:
        ref_bits.append(f"seed={seed}")
    if fold is not None:
        ref_bits.append(f"fold={fold}")
    if ref_bits:
        fig.text(0.99, 0.005, "Referencia: " + ", ".join(ref_bits), ha="right", va="bottom", fontsize=7.0, color="#555555")
    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.965], h_pad=0.8, w_pad=0.7)
    return _save_figure(fig, out_base)


def plot_fig07_confusion_matrix(
    cm: Optional[np.ndarray],
    cm_source: str,
    n_blocks: int,
    crops: Sequence[str],
    out_base: Path,
) -> List[Path]:
    if cm is None or cm.ndim != 2 or cm.shape[0] != len(crops) or cm.shape[1] != len(crops):
        return _empty_placeholder(
            out_base,
            "Matriz de confusión GA+ANFIS B (22 × 22)",
            [
                "No hay hook final_confusion_matrix_<tag>.csv ni auditoría+pares consistentes.",
                "La matriz cm_ga_total no se persiste como CSV en los artefactos actuales.",
                "Datos: n/d (se reconstruirá automáticamente cuando estén las fuentes).",
            ],
        )
    mat = np.asarray(cm, dtype=float)
    total = float(mat.sum())
    log_mat = np.log1p(mat)
    fig, ax = plt.subplots(figsize=(8.6, 7.6))
    im = ax.imshow(log_mat, aspect="auto", interpolation="nearest", cmap="Blues", origin="upper")
    n = len(crops)
    ax.set_xticks(np.arange(n))
    ax.set_xticklabels(list(crops), rotation=90, ha="center", fontsize=6.5)
    ax.set_yticks(np.arange(n))
    ax.set_yticklabels(list(crops), fontsize=6.5)
    ax.set_xlabel("Cultivo predicho")
    ax.set_ylabel("Cultivo real")
    ax.grid(False)
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.45, alpha=0.85)
    ax.tick_params(which="minor", bottom=False, left=False)
    max_log = float(np.nanmax(log_mat)) if log_mat.size else 1.0
    for i in range(n):
        for j in range(n):
            if i != j and mat[i, j] >= 1:
                txt_color = "white" if log_mat[i, j] > 0.65 * max_log else "#222222"
                ax.text(j, i, f"{int(round(mat[i, j]))}", ha="center", va="center", fontsize=5.6, color=txt_color)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Conteo (escala $\\log(1+n)$)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.2)
    blocks_txt = "1 bloque (referencia)" if n_blocks <= 1 else f"{n_blocks} bloques fold×semilla"
    ax.set_title(f"GA+ANFIS B — N = {int(round(total))} ({blocks_txt})", fontsize=10.2, pad=8)
    fig.tight_layout()
    return _save_figure(fig, out_base)


def plot_fig08_permutation_importance(
    perm_df: Optional[pd.DataFrame],
    out_base: Path,
) -> List[Path]:
    if (
        perm_df is None
        or perm_df.empty
        or not {"feature", "model", "importance_mean"}.issubset(perm_df.columns)
    ):
        return _empty_placeholder(
            out_base,
            "Importancia de variables por permutación",
            [
                "No se encontró final_comparativa_permutation_importance*.csv",
                "Fuente esperada: Módulo 2 (Random Forest, GA+ANN, FIS/ANFIS/GA+ANFIS B)",
                "Datos: n/d",
            ],
        )
    df = perm_df.copy()
    df["importance_mean"] = pd.to_numeric(df["importance_mean"], errors="coerce")
    df["importance_std"] = pd.to_numeric(df.get("importance_std", 0.0), errors="coerce").fillna(0.0)
    df = df.dropna(subset=["importance_mean"])
    if df.empty:
        return _empty_placeholder(
            out_base,
            "Importancia de variables por permutación",
            ["El CSV de permutation importance no contiene valores numéricos válidos.", "Datos: n/d"],
        )
    preferred_models = ["Random Forest", "GA+ANN", "FIS Puro B", "ANFIS sin GA B", "GA+ANFIS B"]
    present = list(df["model"].astype(str).unique())
    models = [m for m in preferred_models if m in present] + [m for m in present if m not in preferred_models]
    model_colors = {
        "Random Forest": OKABE["gray"],
        "GA+ANN": OKABE["purple"],
        "FIS Puro B": OKABE["sky"],
        "ANFIS sin GA B": OKABE["green"],
        "GA+ANFIS B": OKABE["vermillion"],
    }

    avg_importance = df.groupby("feature")["importance_mean"].mean().sort_values(ascending=False)
    features = [f for f in avg_importance.index.tolist()]
    fig, ax = plt.subplots(figsize=(8.9, 5.7))
    _clean_axes(ax, "x")
    y = np.arange(len(features))
    m = len(models)
    height = 0.82 / max(1, m)
    for idx, model in enumerate(models):
        color = model_colors.get(model, FAMILY_COLORS.get(model, OKABE["blue"]))
        sub = df[df["model"].astype(str) == model].set_index("feature")
        means = np.array([float(sub.loc[f, "importance_mean"]) if f in sub.index else np.nan for f in features])
        stds = np.array([float(sub.loc[f, "importance_std"]) if (f in sub.index and _is_finite(sub.loc[f, "importance_std"])) else 0.0 for f in features])
        offset = (idx - (m - 1) / 2.0) * height
        valid = np.isfinite(means)
        if np.any(valid):
            ax.barh(
                y[valid] + offset,
                means[valid],
                height=height * 0.9,
                color=color,
                alpha=0.9,
                edgecolor="white",
                linewidth=0.4,
                label=model,
                xerr=stds[valid],
                error_kw={"elinewidth": 0.8, "capsize": 1.6, "ecolor": "#444444"},
            )
    ax.axvline(0.0, color="#444444", linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_LABELS_ES.get(str(f), str(f)) for f in features], fontsize=8.4)
    ax.invert_yaxis()
    ax.set_xlabel("Importancia por permutación (Δ Macro F1)")
    legend = ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.6)
    legend.set_title("Modelo", prop={"size": 7.6, "weight": "bold"})
    if "n_folds_evaluated" in df.columns:
        vals = sorted({int(v) for v in pd.to_numeric(df["n_folds_evaluated"], errors="coerce").dropna().tolist()})
        n_txt = str(vals[0]) if len(vals) == 1 else f"{min(vals)}–{max(vals)}"
        ax.text(
            0.01,
            0.01,
            f"n_folds_evaluated = {n_txt}",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.0,
            color="#555555",
        )
    fig.tight_layout()
    return _save_figure(fig, out_base)


def _rank_descending(values: np.ndarray) -> np.ndarray:
    """Average ranks (1 = highest value), equivalent to scipy rankdata(-x)."""
    arr = np.asarray(values, dtype=float)
    order = np.argsort(-arr, kind="mergesort")
    sorted_vals = arr[order]
    ranks = np.empty(len(arr), dtype=float)
    i = 0
    n = len(arr)
    while i < n:
        j = i
        while j + 1 < n and abs(sorted_vals[j + 1] - sorted_vals[i]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _nemenyi_q(k: int, alpha: float = 0.05) -> float:
    if alpha != 0.05:
        alpha = 0.05
    try:
        from scipy.stats import studentized_range

        return float(studentized_range.ppf(1.0 - alpha, k, np.inf) / math.sqrt(2.0))
    except Exception:
        table = {
            2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949,
            8: 3.031, 9: 3.102, 10: 3.164, 11: 3.219, 12: 3.268, 13: 3.313,
            14: 3.354, 15: 3.391, 16: 3.426, 17: 3.458, 18: 3.489, 19: 3.517,
            20: 3.544,
        }
        if k in table:
            return table[k]
        # Asymptotic normal approximation for larger k.
        try:
            from statistics import NormalDist

            z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
            return float(z * math.sqrt((k - 1) * 1.0) * 0.5 + 2.0)
        except Exception:
            return 3.391


def _chi2_sf(x: float, df: int) -> float:
    try:
        from scipy.stats import chi2

        return float(chi2.sf(x, df))
    except Exception:
        return float("nan")


def _cd_display_color(display: str) -> str:
    for fam in sorted(FAMILY_ORDER, key=len, reverse=True):
        if display.startswith(fam):
            return _model_color(fam)
    return OKABE["gray"]


def plot_rigor01_cd_diagram(
    by_fold_df: Optional[pd.DataFrame],
    out_base: Path,
) -> List[Path]:
    if (
        by_fold_df is None
        or by_fold_df.empty
        or not {"test_macro_f1", "seed", "fold", "model_key"}.issubset(by_fold_df.columns)
    ):
        return _empty_placeholder(
            out_base,
            "Diagrama de diferencia crítica (Friedman + Nemenyi)",
            [
                "No hay final_kfold_results_by_fold*.csv con bloques (seed, fold) y modelos.",
                "Se requieren ≥2 modelos y ≥2 bloques fold×semilla.",
                "Datos: n/d",
            ],
        )
    work = by_fold_df.copy()
    work["test_macro_f1"] = pd.to_numeric(work["test_macro_f1"], errors="coerce")
    work = work.dropna(subset=["test_macro_f1"])
    if "family" in work.columns and "system" in work.columns:
        work["_display"] = [ _display_model(str(f), str(s) if str(s) not in ("nan", "") else "-") for f, s in zip(work["family"], work["system"]) ]
    else:
        work["_display"] = work["model_key"].astype(str)
    pivot = work.pivot_table(
        index=["seed", "fold"], columns="_display", values="test_macro_f1", aggfunc="mean"
    )
    pivot = pivot.dropna(axis=1, how="any").dropna(axis=0, how="any")
    k = int(pivot.shape[1])
    n_blocks = int(pivot.shape[0])
    if k < 2 or n_blocks < 2:
        return _empty_placeholder(
            out_base,
            "Diagrama de diferencia crítica (Friedman + Nemenyi)",
            [
                f"Bloques/modelos insuficientes para Friedman+Nemenyi (k={k}, N={n_blocks}).",
                "Se requieren k≥2 modelos y N≥2 bloques fold×semilla.",
                "Datos: n/d",
            ],
        )
    values = pivot.to_numpy(dtype=float)
    ranks_matrix = np.vstack([_rank_descending(row) for row in values])
    avg_ranks = ranks_matrix.mean(axis=0)
    order = np.argsort(avg_ranks, kind="mergesort")
    models_sorted = [str(pivot.columns[i]) for i in order]
    ranks_sorted = avg_ranks[order]

    # Friedman statistic (average ranks handle ties).
    sums = ranks_matrix.sum(axis=0)
    chi2_stat = float(12.0 / (n_blocks * k * (k + 1)) * np.sum(sums ** 2) - 3.0 * n_blocks * (k + 1))
    p_value = _chi2_sf(chi2_stat, k - 1)
    q_alpha = _nemenyi_q(k, 0.05)
    cd = float(q_alpha * math.sqrt(k * (k + 1) / (6.0 * n_blocks)))

    # Maximal non-significant groups (cliques) by rank span <= CD.
    groups: List[Tuple[int, int]] = []
    for i in range(k):
        j = i
        while j + 1 < k and ranks_sorted[j + 1] - ranks_sorted[i] <= cd + 1e-9:
            j += 1
        groups.append((i, j))
    maximal: List[Tuple[int, int]] = []
    for g in groups:
        if g[1] - g[0] < 1:
            continue
        contained = False
        for h in groups:
            if h == g:
                continue
            if h[0] <= g[0] and g[1] <= h[1] and (h[1] - h[0] > g[1] - g[0] or (h[1] - h[0] == g[1] - g[0] and h[0] < g[0])):
                contained = True
                break
        if not contained:
            maximal.append(g)

    fig, ax = plt.subplots(figsize=(9.8, 6.4))
    ax.set_axis_off()
    x_axis_y = k + 1.2
    ax.set_xlim(0.4, k + 6.4)
    min_y = -0.9 - 0.55 * max(0, len(maximal) - 1)
    ax.set_ylim(min_y - 0.7, k + 2.9)

    # Rank axis at top.
    ax.plot([1, k], [x_axis_y, x_axis_y], color="#222222", linewidth=0.9)
    for tick in range(1, k + 1):
        ax.plot([tick, tick], [x_axis_y, x_axis_y - 0.09], color="#222222", linewidth=0.8)
        ax.text(tick, x_axis_y + 0.13, str(tick), ha="center", va="bottom", fontsize=7.6)
        ax.plot([tick, tick], [-0.2, x_axis_y], color="#DDDDDD", linewidth=0.5, zorder=0)
    ax.text(
        (k + 1) / 2.0,
        x_axis_y + 0.56,
        "Rango medio (1 = mejor → k = peor)",
        ha="center",
        va="bottom",
        fontsize=8.7,
    )
    stats_txt = (
        f"Friedman $\\chi^2$ = {chi2_stat:.2f}, p = {_fmt_p(p_value)}   |   "
        f"k = {k} modelos, N = {n_blocks} bloques fold×semilla   |   "
        f"CD (Nemenyi, $\\alpha$=0.05) = {cd:.2f}"
    )
    ax.text(0.5, k + 2.55, stats_txt, ha="left", va="center", fontsize=8.3, color="#222222")

    # CD bar just below rank axis.
    cd_y = k + 0.72
    x_cd0, x_cd1 = 1.0, min(float(k), 1.0 + cd)
    ax.plot([x_cd0, x_cd1], [cd_y, cd_y], color=OKABE["vermillion"], linewidth=3.0, solid_capstyle="butt")
    ax.plot([x_cd0, x_cd0], [cd_y - 0.09, cd_y + 0.09], color=OKABE["vermillion"], linewidth=1.0)
    ax.plot([x_cd1, x_cd1], [cd_y - 0.09, cd_y + 0.09], color=OKABE["vermillion"], linewidth=1.0)
    ax.text(min(x_cd1 + 0.25, k + 0.1), cd_y, f"CD = {cd:.2f}", ha="left", va="center", fontsize=7.6, color=OKABE["vermillion"])

    # Model rows sorted by average rank.
    top_row_y = k - 1.0
    for idx, (model, rank) in enumerate(zip(models_sorted, ranks_sorted)):
        y = top_row_y - idx
        color = _cd_display_color(model)
        ax.plot([rank, k + 0.55], [y, y], color=color, linewidth=0.8, alpha=0.35, zorder=1)
        ax.scatter([rank], [y], s=30, color=color, edgecolor="white", linewidth=0.5, zorder=3)
        ax.text(k + 0.8, y, f"{model}  ({rank:.2f})", ha="left", va="center", fontsize=7.8)

    # Clique bars.
    for c_idx, (i, j) in enumerate(maximal):
        y = -0.8 - 0.55 * c_idx
        x0, x1 = ranks_sorted[i], ranks_sorted[j]
        ax.plot([x0, x1], [y, y], color=OKABE["blue"], linewidth=2.8, solid_capstyle="round", alpha=0.78)
        ax.plot([x0, x0], [y - 0.08, y + 0.08], color=OKABE["blue"], linewidth=0.9)
        ax.plot([x1, x1], [y - 0.08, y + 0.08], color=OKABE["blue"], linewidth=0.9)
    if maximal:
        ax.text(
            0.5,
            min_y - 0.35,
            "Barras inferiores: grupos sin diferencia significativa (Nemenyi, $\\alpha$=0.05)",
            ha="left",
            va="center",
            fontsize=7.5,
            color=OKABE["blue"],
        )
    fig.tight_layout()
    return _save_figure(fig, out_base)


def plot_rigor02_pruning_stability(
    masks_df: pd.DataFrame,
    source: str,
    crops: Sequence[str],
    out_base: Path,
) -> List[Path]:
    hook_hint = "results/final_pruning_stability_<tag>.csv (system, seed, fold, rule_id, active)"
    if masks_df is None or masks_df.empty:
        return _empty_placeholder(
            out_base,
            "Estabilidad de poda de reglas entre semillas",
            [
                "Máscaras multi-semilla (best_mask) no disponibles en los artefactos actuales.",
                "Hook requerido: " + hook_hint,
                "Datos: n/d",
            ],
        )
    required = {"system", "seed", "rule_idx", "active"}
    if not required.issubset(masks_df.columns):
        return _empty_placeholder(
            out_base,
            "Estabilidad de poda de reglas entre semillas",
            [
                "El hook de estabilidad no tiene las columnas mínimas esperadas.",
                "Hook requerido: " + hook_hint,
                "Datos: n/d",
            ],
        )
    fig_data: Dict[str, Dict[str, Any]] = {}
    for system in ("A", "B", "C"):
        sub = masks_df[masks_df["system"].astype(str) == system]
        if sub.empty:
            continue
        seeds = sorted({int(v) for v in sub["seed"].dropna().astype(int).tolist()})
        if len(seeds) < 2:
            continue
        run_cols = ["seed", "fold"] if "fold" in sub.columns else ["seed"]
        n_runs = int(sub[run_cols].drop_duplicates().shape[0])
        n_rules = int(sub["rule_idx"].max()) + 1
        k_terms = int(round(n_rules / len(crops))) if len(crops) else 0
        if k_terms < 1 or abs(k_terms * len(crops) - n_rules) > 0:
            # Infer from the data if rule_idx is not perfectly dense.
            k_terms = max(1, int(math.ceil(n_rules / max(1, len(crops)))))
        grouped = sub.groupby("rule_idx")["active"].mean().sort_index()
        mat = np.full((len(crops), k_terms), np.nan, dtype=float)
        for ridx, freq in grouped.items():
            ridx_int = int(ridx)
            row = ridx_int // k_terms
            col = ridx_int % k_terms
            if 0 <= row < len(crops) and 0 <= col < k_terms:
                mat[row, col] = float(freq)
        mat = np.nan_to_num(mat, nan=0.0)
        # Mean pairwise Jaccard between seed-level majority masks.
        seed_profiles: Dict[int, np.ndarray] = {}
        for seed, sg in sub.groupby("seed"):
            prof = sg.groupby("rule_idx")["active"].mean().sort_index()
            seed_profiles[int(seed)] = (prof.to_numpy(dtype=float) > 0.5).astype(int)
        jaccards: List[float] = []
        seed_list = sorted(seed_profiles)
        for i in range(len(seed_list)):
            for j in range(i + 1, len(seed_list)):
                a = seed_profiles[seed_list[i]]
                b = seed_profiles[seed_list[j]]
                denom = float(np.sum((a == 1) | (b == 1)))
                jaccards.append(float(np.sum((a == 1) & (b == 1)) / denom) if denom > 0 else float("nan"))
        jaccard_mean = float(np.nanmean(jaccards)) if jaccards else float("nan")
        always_active = int(np.sum(np.isclose(mat, 1.0)))
        never_active = int(np.sum(np.isclose(mat, 0.0)))
        fig_data[system] = {
            "mat": mat,
            "K": k_terms,
            "n_seeds": len(seeds),
            "n_runs": n_runs,
            "jaccard": jaccard_mean,
            "always": always_active,
            "never": never_active,
        }
    if not fig_data:
        return _empty_placeholder(
            out_base,
            "Estabilidad de poda de reglas entre semillas",
            [
                "Se detectó como máximo 1 semilla por sistema (se requieren ≥2 semillas).",
                "Hook requerido: " + hook_hint,
                "Fuente inspeccionada: " + Path(str(source).split(" (")[0]).name,
            ],
        )
    systems = list(fig_data.keys())
    widths = [fig_data[s]["K"] for s in systems]
    fig = plt.figure(figsize=(10.8, 6.5))
    n_sys = len(systems)
    gs = fig.add_gridspec(1, n_sys + 1, width_ratios=widths + [0.35], wspace=0.10)
    axes_list: List[plt.Axes] = []
    for i in range(n_sys):
        ax = fig.add_subplot(gs[0, i], sharey=axes_list[0] if axes_list else None)
        axes_list.append(ax)
    cax = fig.add_subplot(gs[0, n_sys])
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("stability", ["#F3F3F3", "#56B4E9", "#0072B2"])
    im = None
    for idx, (ax, system) in enumerate(zip(axes_list, systems)):
        d = fig_data[system]
        mat = d["mat"]
        im = ax.imshow(mat, aspect="auto", interpolation="nearest", cmap=cmap, vmin=0.0, vmax=1.0)
        k = d["K"]
        ax.set_xticks(np.arange(k))
        ax.set_xticklabels([f"$T_{{{j+1}}}$" for j in range(k)], fontsize=7.8)
        ax.set_xlabel("Término / prototipo")
        ax.set_yticks(np.arange(len(crops)))
        if idx == 0:
            ax.set_yticklabels(list(crops), fontsize=6.8)
        else:
            ax.tick_params(labelleft=False)
        ax.set_title(
            f"Sistema {system} (K={k})\n"
            f"semillas={d['n_seeds']} · bloques={d['n_runs']} · Jaccard={_fmt_num(d['jaccard'], 3)}",
            fontsize=9.0,
        )
        ax.grid(False)
        ax.set_xticks(np.arange(-0.5, k, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(crops), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=0.7)
        ax.tick_params(which="minor", bottom=False, left=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(
            0.02,
            0.98,
            f"siempre activas: {d['always']} · nunca: {d['never']}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.2,
            color="#333333",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.88},
        )
    if im is not None:
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Frecuencia de regla activa", fontsize=7.8)
        cbar.ax.tick_params(labelsize=7.0)
        cbar.outline.set_visible(False)
    fig.text(0.99, 0.01, "Fuente: " + Path(str(source)).name, ha="right", va="bottom", fontsize=7.0, color="#555555")
    fig.subplots_adjust(left=0.065, right=0.955, top=0.88, bottom=0.14)
    return _save_figure(fig, out_base)


def plot_rigor03_calibration(
    calib_data: Optional[Dict[str, Dict[str, Any]]],
    source: str,
    tag: str,
    out_base: Path,
) -> List[Path]:
    if not calib_data:
        return _empty_placeholder(
            out_base,
            "Curva de calibración / fiabilidad",
            [
                "Sin probabilidades por muestra en los artefactos actuales.",
                "ECE = n/d   ·   Brier = n/d",
                f"Hook requerido: results/final_calibration_{tag}.csv",
                "Esquema: model, y_true, prob_<clase>...  (o model, y_true, y_pred, prob)",
            ],
        )
    models = list(calib_data.keys())
    n_models = len(models)
    n_cols = min(3, n_models)
    n_rows = int(math.ceil(n_models / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(4.35 * n_cols, 3.85 * n_rows),
        squeeze=False,
    )
    axes_flat = axes.ravel()
    palette = [OKABE["blue"], OKABE["vermillion"], OKABE["green"], OKABE["orange"], OKABE["purple"], OKABE["sky"]]
    for idx, model in enumerate(models):
        ax = axes_flat[idx]
        _clean_axes(ax, "both")
        entry = calib_data[model]
        conf = np.asarray(entry["confidence"], dtype=float)
        correct = np.asarray(entry["correct"], dtype=float)
        ece = compute_ece(conf, correct, n_bins=10)
        brier = float(entry.get("brier", float("nan")))
        color = palette[idx % len(palette)]
        ax.plot([0, 1], [0, 1], linestyle="--", color="#777777", linewidth=1.0, label="Calibración perfecta")
        xs, ys, ns = reliability_curve(conf, correct, n_bins=10)
        ax.plot(xs, ys, marker="o", markersize=4.5, linewidth=1.6, color=color, label="Modelo")
        ax.fill_between(xs, ys, xs, color=color, alpha=0.10)
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set_aspect("equal", adjustable="box")
        ax.set_title(str(model), fontsize=9.5)
        ax.set_xlabel("Confianza media")
        if idx % n_cols == 0:
            ax.set_ylabel("Exactitud empírica")
        ax.text(
            0.04,
            0.96,
            f"ECE = {_fmt_num(ece, 4)}\nBrier = {_fmt_num(brier, 4)}\nN = {_fmt_int(entry.get('n'))}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.6,
            color="#222222",
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.9},
        )
        handles = [
            Line2D([0], [0], linestyle="--", color="#777777", linewidth=1.0, label="Perfecta"),
            Line2D([0], [0], marker="o", color=color, linewidth=1.4, markersize=4.5, label="Observada"),
        ]
        ax.legend(handles=handles, loc="lower right", fontsize=6.8, frameon=True, framealpha=0.9)
    for ax in axes_flat[n_models:]:
        ax.axis("off")
    fig.text(
        0.5,
        0.005,
        "ECE con 10 bins de igual ancho; Brier multiclase = media de $\\sum_c (p_c - y_c)^2$ "
        "(o confianza-acierto si el hook solo aporta prob. de la clase predicha).",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#555555",
    )
    fig.tight_layout(rect=[0.0, 0.03, 1.0, 1.0])
    return _save_figure(fig, out_base)


def _write_latex(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _compact_model_name(family: str, system: str) -> str:
    """Return abbreviated model name for compact table."""
    if system in ("", "-", "nan", None) or (isinstance(system, float) and pd.isna(system)):
        if family == "MLP Base":
            return "MLP Base"
        if family == "Decision Tree":
            return "DT"
        if family == "Random Forest":
            return "RF"
        if family == "GA+ANN":
            return "GA+ANN"
        return str(family)
    # With system
    if family == "FIS Puro":
        return f"FIS {system}"
    if family == "ANFIS sin GA":
        return f"ANFIS {system}"
    if family == "GA+FIS":
        return f"GA+FIS {system}"
    if family == "GA+ANFIS":
        return f"GA+ANFIS {system}"
    return f"{family} {system}"


def build_table_m1(master_df: Optional[pd.DataFrame], tag: str, out_path: Path) -> Path:
    """Build the readable 9-column M1 table (16 models in ``full``)."""
    n_models = len(master_df) if master_df is not None else 0
    n_runs_vals = sorted({int(round(float(v))) for v in (master_df.get("n_runs", []) if master_df is not None else []) if _is_finite(v)})
    n_txt = str(n_runs_vals[0]) if len(n_runs_vals) == 1 else "n/d"
    lines = [
        "% Generado automáticamente por src/paper_figures.py; no editar a mano.",
        f"% Tag de artefactos: {tag}",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Comparativa maestra de los 16 modelos en K-Fold (conjunto de prueba; "
        + (f"$n={n_txt}$ bloques fold$\\times$semilla por modelo" if n_txt != "n/d" else "$n$ no disponible")
        + r"): rendimiento, complejidad, coste de inferencia y parsimonia.}",
        r"\label{tab:M1}",
        r"\tiny",
        r"\setlength{\tabcolsep}{1.4pt}",
        r"\begin{tabular}{@{}lrrrrrrrr@{}}",
        r"\hline",
        r"Modelo & Acc. & Macro F1 & $\kappa$/MCC & Reglas & Paráms. & "
        r"Inf. (ms) & Mem. (MB) & Parsim. \\",
        r"\hline",
    ]
    if master_df is not None and not master_df.empty:
        for _, row in master_df.iterrows():
            family = str(row.get("family", ""))
            system = str(row.get("system", ""))
            display = _tex_escape(_compact_model_name(family, system))
            is_rf = bool(row.get("is_rf"))
            is_dt = bool(row.get("is_dt"))
            acc = _fmt_num(row.get("test_accuracy_mean"), 4)
            f1 = _fmt_num(row.get("test_macro_f1_mean"), 4)
            k = row.get("kappa")
            mcc = row.get("mcc")
            kmcc = f"{_fmt_num(k, 4)}/{_fmt_num(mcc, 4)}" if _is_finite(k) and _is_finite(mcc) else "---"
            if is_rf:
                rules = "---"
                params = "---"
            elif is_dt:
                rules = "---"
                params = "34 hojas"
            else:
                rules_val = row.get("active_rules_mean")
                rules = f"{float(rules_val):.1f}" if _is_finite(rules_val) else "---"
                prm_val = row.get("trainable_params_mean")
                params = f"{float(prm_val):.0f}" if _is_finite(prm_val) else "---"
            inf = _fmt_num(row.get("inference_ms_mean"), 4)
            mem = _fmt_num(row.get("memory_mb_mean"), 4)
            p100 = row.get("f1_per_100_params")
            prule = row.get("f1_per_active_rule")
            if is_rf or is_dt:
                pars = "---"
            elif _is_finite(p100) and _is_finite(prule):
                pars = f"{float(p100):.4f}/{float(prule):.4f}"
            elif _is_finite(p100):
                pars = f"{float(p100):.4f}/---"
            else:
                pars = "---"
            vals = [display, acc, f1, kmcc, rules, params, inf, mem, pars]
            lines.append(" & ".join(vals) + r" \\")
    else:
        lines.append(r"\multicolumn{9}{c}{Datos no disponibles (n/d)} \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{0.98\linewidth}",
        r"\scriptsize\textit{Notas:} K-Fold estratificado 5$\times$5 semillas $\{10,20,30,40,50\}$, $n=25$ bloques/modelo "
        r"(corrida \texttt{full}: 389 runs). Acc./Macro F1: medias 25 bloques; dispersión en CSV auxiliar. "
        r"$\kappa$/MCC: medias exactas 25 runs (sin faltantes). Reglas act.: media $m_r=1$ tras reparación. "
        r"Paráms.: media Ec.~(\ref{eq:param-count}); incluye premisas/consecuentes activos "
        r"(en ANFIS/GA+ANFIS premisas congeladas por AG). DT: 34 hojas (ref. estructural). "
        r"RF: \texttt{---} (ensamble 300 árboles; $\approx 20\,823$ hojas, $\approx 41\,347$ nodos/run en CSV). "
        r"Inf./Mem.: medias prueba. Parsim.: $100\,\mathrm{MacroF1}/N_{\mathrm{par}}$ / $\mathrm{MacroF1}/R_{act}$; "
        r"\texttt{---} si no aplica. 16 modelos $n=25$; sustituye versión \texttt{standard}.",
        r"\end{minipage}",
        r"\end{table}",
        "",
    ]
    return _write_latex(out_path, "\n".join(lines))


def build_table_m2(
    pareto_df: Optional[pd.DataFrame],
    tests_df: Optional[pd.DataFrame],
    tag: str,
    out_path: Path,
    friedman_df: Optional[pd.DataFrame] = None,
    wilcoxon_df: Optional[pd.DataFrame] = None,
) -> Path:
    lines = [
        "% Generado automáticamente por src/paper_figures.py; no editar a mano.",
        f"% Tag de artefactos: {tag}",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Compromiso y significancia: (A) frente de Pareto en Validation "
        r"(seed=10, fold=1; 12 puntos) y (B) Friedman global con RF y Wilcoxon "
        r"pareado con corrección de Holm--Bonferroni (n=25 bloques).}",
        r"\label{tab:M2}",
        r"\scriptsize",
        r"\textbf{Panel A --- Frente de Pareto (Macro F1 Validation; seed=10, fold=1)}\\[2pt]",
        r"\begin{tabular}{@{}llrrrrrrr@{}}",
        r"\hline",
        r"Sistema & Pesos & Seed & Fold & Reglas act. & Macro F1 Val. & Macro F1 Test & Parámetros & Pareto \\",
        r"\hline",
    ]
    if pareto_df is not None and not pareto_df.empty:
        for _, row in pareto_df.iterrows():
            opt_raw = row.get("pareto_optimal", False)
            opt = str(opt_raw).strip().lower() in ("true", "1", "yes", "sí", "si")
            vals = [
                _tex_escape(row.get("system", "")),
                _tex_escape(row.get("weights", "")),
                _fmt_int(row.get("seed")),
                _fmt_int(row.get("fold")),
                _fmt_int(row.get("active_rules")),
                _fmt_num(row.get("val_macro_f1"), 4),
                _fmt_num(row.get("test_macro_f1"), 4),
                _fmt_int(row.get("trainable_params")),
                "Sí" if opt else "No",
            ]
            lines.append(" & ".join(vals) + r" \\")
    else:
        lines.append(r"\multicolumn{9}{c}{Datos no disponibles (n/d)} \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\par\bigskip",
        r"\textbf{Panel B --- Friedman global y Wilcoxon pareado + Holm (16 modelos; n=25)}\\[2pt]",
        r"\begin{tabular}{@{}llrrrrr@{}}",
        r"\hline",
        r"Prueba & Comparación & $n$ & Estadístico & $p$ & $p_{\mathrm{Holm}}$ & $<0.05$ \\",
        r"\hline",
    ]
    used_new = friedman_df is not None and wilcoxon_df is not None and not friedman_df.empty and not wilcoxon_df.empty
    if used_new:
        for _, row in friedman_df.iterrows():
            label = str(row.get("test", ""))
            if label == "Friedman_16":
                comp = "16 modelos (Cuadro~\\ref{tab:M1})"
            else:
                comp = "7 modelos (MLP Base, GA+ANN, RF, FIS B, GA+FIS B, ANFIS B, GA+ANFIS B)"
            vals = [
                "Friedman",
                comp,
                _fmt_int(row.get("n_blocks")),
                _fmt_num(row.get("statistic"), 3),
                _fmt_p(row.get("p_value")),
                "---",
                "Sí" if bool(row.get("significant_0.05")) else "No",
            ]
            lines.append(" & ".join(vals) + r" \\")
        for _, row in wilcoxon_df.iterrows():
            vals = [
                "Wilcoxon",
                _tex_escape(row.get("comparison", "")),
                _fmt_int(row.get("n_blocks")),
                _fmt_num(row.get("statistic"), 1),
                _fmt_p(row.get("p_value")),
                _fmt_p(row.get("p_holm")),
                "Sí" if bool(row.get("significant_holm_0.05")) else "No",
            ]
            lines.append(" & ".join(vals) + r" \\")
    elif tests_df is not None and not tests_df.empty:
        ordered = tests_df.copy()
        ordered["_is_wilcoxon"] = ordered.get("test", "").astype(str).str.lower().eq("wilcoxon")
        ordered = ordered.sort_values("_is_wilcoxon", kind="mergesort")
        for _, row in ordered.iterrows():
            vals = [
                _tex_escape(row.get("test", "")),
                _tex_escape(row.get("comparison", "")),
                _fmt_int(row.get("n_blocks")),
                _fmt_num(row.get("statistic"), 4),
                _fmt_p(row.get("p_value")),
                "---",
                "Sí" if str(row.get("significant_0.05", False)).strip().lower() in ("true", "1", "yes", "sí", "si") else "No",
            ]
            lines.append(" & ".join(vals) + r" \\")
    else:
        lines.append(r"\multicolumn{7}{c}{Datos no disponibles (n/d)} \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{0.97\linewidth}",
        r"\footnotesize\textit{Notas:} Panel A: 12 puntos del barrido de pesos para A/B/C; el frente ordena por "
        r"Macro F1 de \textbf{Validation} (no Test), con seed=10 y fold=1, por lo que no crece con \texttt{full}; "
        r"6 de 12 puntos son no dominados. "
        r"Panel B: Friedman global sobre Macro F1 de prueba en 25 bloques (7 modelos representativos y sensibilidad "
        r"sobre los 16); Wilcoxon pareado por bloque (seed,fold) sobre la familia principal de 11 contrastes. "
        r"$p_{\mathrm{Holm}}$ aplica Holm--Bonferroni dentro de esa familia de 11; los valores $p$ se reportan como "
        r"desigualdad cuando son indistinguibles de cero y nunca como $p=0$. "
        r"El contraste GA+ANFIS (C) vs. GA+ANFIS (B) no alcanza 0.05 tras Holm; el resto de la familia sí. "
        r"RF se incluye en M1 y en las pruebas; sus hojas/nodos no se interpretan como reglas ni parámetros.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ]
    return _write_latex(out_path, "\n".join(lines))


def build_table_m3(ablation_df: Optional[pd.DataFrame], tag: str, out_path: Path) -> Path:
    lines = [
        "% Generado automáticamente por src/paper_figures.py; no editar a mano.",
        f"% Tag de artefactos: {tag}",
        r"\begin{table*}[htbp]",
        r"\centering",
        r"\caption{Criticidad de reglas por sistema y categoría de impacto (ablación leave-one-rule-out; una referencia por sistema: A seed=50/fold=4, B seed=30/fold=4, C seed=40/fold=5).}",
        r"\label{tab:M3}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}llrrrrlrl@{}}",
        r"\hline",
        r"Sistema & Categoría & $n$ & $\overline{\Delta\mathrm{F1}}$ & $\min\Delta\mathrm{F1}$ & $\max\Delta\mathrm{F1}$ & Top regla & Top cultivo & Top $\Delta\mathrm{F1}$ \\",
        r"\hline",
    ]
    seed_fold_txt = "seed/fold no disponibles"
    if ablation_df is not None and not ablation_df.empty:
        df = ablation_df.copy()
        df["delta_f1"] = pd.to_numeric(df["delta_f1"], errors="coerce")
        df = df.dropna(subset=["delta_f1"])
        if not df.empty:
            systems = [s for s in ("A", "B", "C") if s in df["system"].astype(str).unique()]
            systems += [s for s in sorted(df["system"].astype(str).unique()) if s not in systems]
            grouped_refs: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], List[str]] = {}
            for system in systems:
                sub_ref = df[df["system"].astype(str) == system]
                s_seeds = tuple(sorted({int(v) for v in pd.to_numeric(sub_ref.get("seed"), errors="coerce").dropna().tolist()}))
                s_folds = tuple(sorted({int(v) for v in pd.to_numeric(sub_ref.get("fold"), errors="coerce").dropna().tolist()}))
                grouped_refs.setdefault((s_seeds, s_folds), []).append(system)
            parts = []
            for (s_seeds, s_folds), sys_list in grouped_refs.items():
                seed_part = f"seed={','.join(map(str, s_seeds))}" if s_seeds else "seed=n/d"
                fold_part = f"fold={','.join(map(str, s_folds))}" if s_folds else "fold=n/d"
                parts.append(f"{'/'.join(sys_list)}: {seed_part}, {fold_part}")
            if parts and any(s or f for s, f in grouped_refs.keys()):
                seed_fold_txt = "; ".join(parts)
            present_cats = df.get("impact_category", pd.Series(dtype=str)).astype(str).unique().tolist()
            categories = [c for c in CATEGORY_ORDER if c in present_cats] + [c for c in present_cats if c not in CATEGORY_ORDER]
            wrote_any = False
            for system in systems:
                sub_sys = df[df["system"].astype(str) == system]
                for category in categories:
                    sub = sub_sys[sub_sys["impact_category"].astype(str) == category]
                    if sub.empty:
                        continue
                    wrote_any = True
                    top_row = sub.sort_values(
                        ["delta_f1", "mean_firing_weight"] if "mean_firing_weight" in sub.columns else ["delta_f1"],
                        ascending=[False, False] if "mean_firing_weight" in sub.columns else [False],
                    ).iloc[0]
                    rid = top_row.get("rule_id", "")
                    rid_txt = f"R{int(rid)}" if _is_finite(rid) else str(rid)
                    vals = [
                        _tex_escape(system),
                        _tex_escape(category),
                        _fmt_int(len(sub)),
                        _fmt_num(sub["delta_f1"].mean(), 4),
                        _fmt_num(sub["delta_f1"].min(), 4),
                        _fmt_num(sub["delta_f1"].max(), 4),
                        _tex_escape(rid_txt),
                        _tex_escape(top_row.get("crop", "")),
                        _fmt_num(top_row.get("delta_f1"), 4),
                    ]
                    lines.append(" & ".join(vals) + r" \\")
            if not wrote_any:
                lines.append(r"\multicolumn{9}{c}{Datos no disponibles (n/d)} \\")
        else:
            lines.append(r"\multicolumn{9}{c}{Datos no disponibles (n/d)} \\")
    else:
        lines.append(r"\multicolumn{9}{c}{Datos no disponibles (n/d)} \\")
    lines += [
        r"\hline",
        r"\end{tabular}",
        r"\par\smallskip",
        r"\begin{minipage}{0.97\linewidth}",
        r"\footnotesize\textit{Notas:} $\Delta\mathrm{F1}=\mathrm{F1}_{\mathrm{val,full}}-\mathrm{F1}_{\mathrm{val,sin\ regla}}$ "
        r"(positivo = la regla contribuye). La ablación es de referencia "
        + _tex_escape(seed_fold_txt)
        + r" (no procede de todos los bloques fold$\times$semilla y no crece automáticamente con \texttt{full}). "
        r"La categoría \emph{Marginal/Redundante} no implica $\Delta\mathrm{F1}=0$ exacto: contiene deltas "
        r"pequeños positivos y negativos. \emph{Crítica} agrupa las reglas de mayor contribución.",
        r"\end{minipage}",
        r"\end{table*}",
        "",
    ]
    return _write_latex(out_path, "\n".join(lines))


def _planned_paths(figures_dir: Path, tables_dir: Path) -> List[Path]:
    planned: List[Path] = []
    for name, _ in MAIN_FIGURES + RIGOR_FIGURES:
        for fmt in FIGURE_FORMATS:
            planned.append(figures_dir / f"{name}.{fmt}")
    for name, _ in MASTER_TABLES:
        planned.append(tables_dir / f"{name}.tex")
    return planned


def _print_dry_run(
    resolver: ArtifactResolver,
    figures_dir: Path,
    tables_dir: Path,
    sources: Dict[str, Optional[Path]],
    hooks: Dict[str, Optional[Path]],
) -> None:
    print(f"Tag: {resolver.tag}")
    print(f"Results dir: {resolver.results_dir}")
    print("\nFuentes resueltas:")
    for label, path in sources.items():
        if path is None:
            print(f"  [missing] {label}")
        else:
            suffix = "" if path.exists() else " (no existe)"
            try:
                rel = path.relative_to(PROJECT_ROOT)
            except Exception:
                rel = path
            print(f"  [ok] {label}: {rel}{suffix}")
    print("\nHooks opcionales:")
    for label, path in hooks.items():
        if path is None:
            print(f"  [missing] {label}")
        else:
            try:
                rel = path.relative_to(PROJECT_ROOT)
            except Exception:
                rel = path
            print(f"  [ok] {label}: {rel}")
    planned = _planned_paths(figures_dir, tables_dir)
    print(f"\nSalidas planificadas ({len(planned)} archivos, dry-run: no se escribe nada):")
    for path in planned:
        try:
            rel = path.relative_to(PROJECT_ROOT)
        except Exception:
            rel = path
        print(f"  {rel}")


def run_build(args: argparse.Namespace) -> int:
    tag = str(args.tag)
    resolver = ArtifactResolver(tag=tag, results_dir=Path(args.results_dir).resolve())
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    figures_dir = Path(args.figures_dir).resolve() if args.figures_dir else (output_dir / "figures" if output_dir else DEFAULT_FIGURES_DIR)
    tables_dir = Path(args.tables_dir).resolve() if args.tables_dir else (output_dir / "tables" if output_dir else DEFAULT_TABLES_DIR)

    all16 = resolver.find("final_kfold_metrics_all16", ".csv")
    new_summary = resolver.find("final_metrics_summary", ".csv")
    friedman_new = resolver.find("final_friedman_tests_full16", ".csv")
    wilcoxon_new = resolver.find("final_wilcoxon_holm_full16", ".csv")
    sources: Dict[str, Optional[Path]] = {
        "kfold_by_fold": all16 or resolver.find("final_kfold_results_by_fold", ".csv"),
        "summary_mean_std": new_summary or resolver.find("final_summary_mean_std", ".csv"),
        "pareto_front": resolver.find("final_pareto_front", ".csv"),
        "statistical_tests": resolver.find("final_statistical_tests", ".csv"),
        "friedman_tests": friedman_new,
        "wilcoxon_holm": wilcoxon_new,
        "rule_ablation_report": resolver.find("final_rule_ablation_report", ".csv"),
        "falsas_alarmas_por_cultivo": resolver.find("final_falsas_alarmas_por_cultivo", ".csv"),
        "permutation_importance": resolver.find("final_comparativa_permutation_importance", ".csv"),
        "class_coverage_report": resolver.find("final_class_coverage_report", ".csv"),
        "auditoria_aciertos_fallas": resolver.find("final_auditoria_aciertos_fallas_por_cultivo", ".csv"),
        "pares_confundidos": resolver.find("final_pares_confundidos_test", ".csv"),
        "runs_json": resolver.find_runs(),
        "best_chromosomes_json": resolver.find_best_chromosomes(),
        "master_summary": resolver.find("final_master_summary", ".csv"),
    }
    hooks: Dict[str, Optional[Path]] = {
        "confusion_matrix_csv": resolver.find_hook("final_confusion_matrix", ".csv"),
        "pruning_stability_csv": resolver.find_hook("final_pruning_stability", ".csv"),
        "pruning_stability_json": resolver.find_hook("final_pruning_stability", ".json"),
        "calibration_csv": resolver.find_hook("final_calibration", ".csv"),
    }

    if args.dry_run:
        _print_dry_run(resolver, figures_dir, tables_dir, sources, hooks)
        return 0

    _ensure_matplotlib_style()

    by_fold = _read_csv_optional(sources["kfold_by_fold"])
    summary = _read_csv_optional(sources["summary_mean_std"])
    if summary is None:
        summary = _read_csv_optional(sources["master_summary"])
    pareto = _read_csv_optional(sources["pareto_front"])
    tests = _read_csv_optional(sources["statistical_tests"])
    friedman_df = _read_csv_optional(sources.get("friedman_tests"))
    wilcoxon_df = _read_csv_optional(sources.get("wilcoxon_holm"))
    ablation = _read_csv_optional(sources["rule_ablation_report"])
    falsas = _read_csv_optional(sources["falsas_alarmas_por_cultivo"])
    perm = _read_csv_optional(sources["permutation_importance"])
    coverage_df = _read_csv_optional(sources["class_coverage_report"])
    audit_df = _read_csv_optional(sources["auditoria_aciertos_fallas"])
    pairs_df = _read_csv_optional(sources["pares_confundidos"])
    runs = _load_runs(sources["runs_json"])

    master = build_master_metrics(summary, falsas)
    crops = _crop_names(coverage_df, falsas)
    coverage_run = _find_run(runs, "Coverage Ablation")
    rule_run = _find_rule_ablation_run(runs)
    cm, cm_source, cm_blocks = reconstruct_confusion_matrix(resolver, audit_df, pairs_df, crops)

    print(f"Tag={tag} | figuras -> {figures_dir} | tablas -> {tables_dir}")
    if runs:
        fam_counts: Dict[str, int] = {}
        for run in runs:
            fam = str(run.get("family", "?"))
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
        print(f"Runs cargados: {len(runs)} ({', '.join(f'{k}:{v}' for k, v in sorted(fam_counts.items()))})")
    else:
        print("[warn] no se cargó ningún run desde final_runs_*.json; se usarán placeholders donde falte dato")

    n_written = 0
    for name, _legacy in MAIN_FIGURES:
        out_base = figures_dir / name
        if name == "fig01_kfold_boxplot_f1":
            paths = plot_fig01_kfold_boxplot(by_fold, master, out_base)
        elif name == "fig02_pareto_front_ABC":
            paths = plot_fig02_pareto_front(pareto, out_base)
        elif name == "fig03_class_coverage_rice_jute":
            paths = plot_fig03_class_coverage(coverage_run, crops, out_base)
        elif name == "fig04_rule_pruning_heatmap_22xK":
            paths = plot_fig04_rule_pruning_heatmap(rule_run, crops, out_base)
        elif name == "fig05_rule_ablation_importance":
            paths = plot_fig05_rule_ablation(ablation, out_base)
        elif name == "fig06_mfs_asymmetric_reconfig_ABC":
            paths = plot_fig06_mfs_reconfiguration(rule_run, out_base)
        elif name == "fig07_confusion_matrix_GA_ANFIS_B":
            paths = plot_fig07_confusion_matrix(cm, cm_source, cm_blocks, crops, out_base)
        elif name == "fig08_permutation_importance":
            paths = plot_fig08_permutation_importance(perm, out_base)
        else:  # pragma: no cover - catalog is fixed
            continue
        n_written += len(paths)
        print(f"  [ok] {name}: {len(paths)} formatos ({', '.join(p.suffix.lstrip('.') for p in paths)})")

    # Rigor figures (3)
    stab_masks, stab_source = load_pruning_stability_masks(resolver)
    calib_data, calib_source = load_calibration_hook(resolver)
    rigor_calls = [
        ("rigor01_cd_friedman_nemenyi", lambda b: plot_rigor01_cd_diagram(by_fold, b)),
        (
            "rigor02_rule_pruning_stability",
            lambda b: plot_rigor02_pruning_stability(stab_masks, stab_source, crops, b),
        ),
        (
            "rigor03_calibration_reliability",
            lambda b: plot_rigor03_calibration(calib_data, calib_source, tag, b),
        ),
    ]
    for name, fn in rigor_calls:
        paths = fn(figures_dir / name)
        n_written += len(paths)
        print(f"  [ok] {name}: {len(paths)} formatos")

    # Master LaTeX tables (3)
    table_outputs = [
        build_table_m1(master, tag, tables_dir / "tabla_M1_comparativa_maestra.tex"),
        build_table_m2(pareto, tests, tag, tables_dir / "tabla_M2_pareto_significancia.tex", friedman_df, wilcoxon_df),
        build_table_m3(ablation, tag, tables_dir / "tabla_M3_criticidad_reglas.tex"),
    ]
    for path in table_outputs:
        n_written += 1
        print(f"  [ok] tabla: {path}")
    print(f"Total archivos escritos: {n_written}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Genera las 8 figuras curadas + 3 figuras de rigor (PDF/SVG/PNG 300 dpi) "
            "y las 3 tablas maestras LaTeX a partir de los artefactos con tag."
        ),
        epilog=(
            "Ejemplos: 'uv run python src/paper_figures.py --dry-run --tag full' | "
            "'uv run python src/paper_figures.py --tag full' | "
            "'uv run python src/paper_figures.py --tag standard --output-dir /tmp/opencode/paper_standard'"
        ),
    )
    parser.add_argument(
        "--tag",
        default="full",
        help="Tag de artefactos en results/ (default: full; 'standard' usa los nombres canónicos legados).",
    )
    parser.add_argument(
        "--results-dir",
        default=str(RESULTS_DIR),
        help="Directorio de artefactos CSV/JSON (default: results/).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directorio base alternativo; escribe en <output-dir>/figures y <output-dir>/tables.",
    )
    parser.add_argument("--figures-dir", default=None, help="Directorio de figuras (default: paper/figures).")
    parser.add_argument("--tables-dir", default=None, help="Directorio de tablas (default: paper/tables).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra fuentes resueltas, hooks y salidas planificadas sin escribir archivos.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return run_build(args)


if __name__ == "__main__":
    raise SystemExit(main())
