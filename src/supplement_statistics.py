#!/usr/bin/env python3
"""Pruebas estadísticas del manuscrito COMIA 2027 con 16 modelos y Holm-Bonferroni.

Lee las métricas por run del suplemento (``final_kfold_metrics_all16_full.csv``),
calcula:
  * Friedman global sobre el conjunto representativo de 7 modelos (incluye RF)
    y, como sensibilidad, sobre los 16 modelos;
  * 11 contrastes Wilcoxon pareados por bloque (seed, fold), n=25, incluyendo
    los cuatro contrastes exigidos (DT vs GA+ANFIS C, RF vs DT, RF vs GA+ANFIS C,
    GA+ANFIS C vs B);
  * ajuste de Holm-Bonferroni sobre la familia de 11 Wilcoxon (y sobre la de 16
    como sensibilidad);
  * valores p crudos y ajustados sin redondear a cero; se guarda además una
    representación literal como desigualdad cuando el p es indistinguible de 0.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "results"
METRICS_CSV = RESULTS / "final_kfold_metrics_all16_full.csv"

MODEL_LABELS = {
    "MLP Base": "MLP Base",
    "Decision Tree (34 hojas)": "Decision Tree",
    "GA+ANN": "GA+ANN",
    "FIS Puro (A)": "FIS Puro (A)",
    "ANFIS sin GA (A)": "ANFIS sin GA (A)",
    "GA+FIS (A)": "GA+FIS (A)",
    "GA+ANFIS (A)": "GA+ANFIS (A)",
    "FIS Puro (B)": "FIS Puro (B)",
    "ANFIS sin GA (B)": "ANFIS sin GA (B)",
    "GA+FIS (B)": "GA+FIS (B)",
    "GA+ANFIS (B)": "GA+ANFIS (B)",
    "FIS Puro (C)": "FIS Puro (C)",
    "ANFIS sin GA (C)": "ANFIS sin GA (C)",
    "GA+FIS (C)": "GA+FIS (C)",
    "GA+ANFIS (C)": "GA+ANFIS (C)",
    "Random Forest": "Random Forest",
}

PAIRWISE: List[Tuple[str, str, str]] = [
    ("MLP Base", "GA+ANN", "MLP Base vs GA+ANN"),
    ("FIS Puro (A)", "GA+FIS (A)", "FIS Puro (A) vs GA+FIS (A)"),
    ("ANFIS sin GA (A)", "GA+ANFIS (A)", "ANFIS sin GA (A) vs GA+ANFIS (A)"),
    ("FIS Puro (B)", "GA+FIS (B)", "FIS Puro (B) vs GA+FIS (B)"),
    ("ANFIS sin GA (B)", "GA+ANFIS (B)", "ANFIS sin GA (B) vs GA+ANFIS (B)"),
    ("FIS Puro (C)", "GA+FIS (C)", "FIS Puro (C) vs GA+FIS (C)"),
    ("ANFIS sin GA (C)", "GA+ANFIS (C)", "ANFIS sin GA (C) vs GA+ANFIS (C)"),
    ("Decision Tree (34 hojas)", "GA+ANFIS (C)", "Decision Tree vs GA+ANFIS (C)"),
    ("Random Forest", "Decision Tree (34 hojas)", "Random Forest vs Decision Tree"),
    ("Random Forest", "GA+ANFIS (C)", "Random Forest vs GA+ANFIS (C)"),
    ("GA+ANFIS (C)", "GA+ANFIS (B)", "GA+ANFIS (C) vs GA+ANFIS (B)"),
]

FRIEDMAN_7 = [
    "MLP Base",
    "GA+ANN",
    "Random Forest",
    "FIS Puro (B)",
    "GA+FIS (B)",
    "ANFIS sin GA (B)",
    "GA+ANFIS (B)",
]

FRIEDMAN_16 = list(MODEL_LABELS.keys())


def holm(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * p[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return adj


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) == 0 or np.allclose(a, b):
        return 0.0, 1.0
    # 'auto' uses exact p when n<=50 and no zeros/ties; otherwise normal approx.
    res = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided", method="auto")
    return float(res.statistic), float(res.pvalue)


def p_literal(p: float) -> str:
    """Represent a p-value without printing an exact literal zero."""
    if p == 0.0:
        return "< 1e-300"
    return f"{p:.4g}"


def main() -> int:
    df = pd.read_csv(METRICS_CSV)
    # keep 25 blocks per model
    pivot = df.pivot_table(index=["seed", "fold"], columns="model_key", values="test_macro_f1", aggfunc="mean")

    # Friedman
    friedman_rows = []
    for label, keys in (("Friedman_7", FRIEDMAN_7), ("Friedman_16", FRIEDMAN_16)):
        block = pivot[keys].dropna()
        stat, p = friedmanchisquare(*[block[k].to_numpy() for k in keys])
        friedman_rows.append(
            {
                "test": label,
                "comparison": " / ".join(MODEL_LABELS[k] for k in keys),
                "models": len(keys),
                "n_blocks": int(len(block)),
                "statistic": float(stat),
                "p_value": float(p),
                "p_literal": p_literal(float(p)),
                "significant_0.05": bool(p < 0.05),
            }
        )

    # Wilcoxon family (11)
    w_rows = []
    for left, right, label in PAIRWISE:
        block = pivot[[left, right]].dropna()
        stat, p = safe_wilcoxon(block[left].to_numpy(), block[right].to_numpy())
        w_rows.append(
            {
                "test": "Wilcoxon",
                "comparison": label,
                "left": left,
                "right": right,
                "n_blocks": int(len(block)),
                "statistic": float(stat),
                "delta_mean_f1": float(np.mean(block[left] - block[right])),
                "p_value": float(p),
                "p_literal": p_literal(float(p)),
            }
        )
    pvals = np.array([r["p_value"] for r in w_rows], dtype=float)
    adj = holm(pvals)
    for row, pa in zip(w_rows, adj):
        row["p_holm"] = float(pa)
        row["p_holm_literal"] = p_literal(float(pa))
        row["significant_holm_0.05"] = bool(pa < 0.05)
        row["significant_raw_0.05"] = bool(row["p_value"] < 0.05)

    # Holm sensitivity over all-16 pairwise contrasts (descriptive, in CSV only)
    keys16 = list(MODEL_LABELS.keys())
    extra_rows = []
    for i in range(len(keys16)):
        for j in range(i + 1, len(keys16)):
            left, right = keys16[i], keys16[j]
            block = pivot[[left, right]].dropna()
            stat, p = safe_wilcoxon(block[left].to_numpy(), block[right].to_numpy())
            extra_rows.append(
                {
                    "test": "Wilcoxon_all16",
                    "comparison": f"{MODEL_LABELS[left]} vs {MODEL_LABELS[right]}",
                    "left": left,
                    "right": right,
                    "n_blocks": int(len(block)),
                    "statistic": float(stat),
                    "delta_mean_f1": float(np.mean(block[left] - block[right])),
                    "p_value": float(p),
                    "p_literal": p_literal(float(p)),
                }
            )
    all16 = pd.DataFrame(extra_rows)
    all16["p_holm"] = holm(all16["p_value"].to_numpy())
    all16["p_holm_literal"] = [p_literal(float(x)) for x in all16["p_holm"]]
    all16["significant_holm_0.05"] = all16["p_holm"] < 0.05

    friedman_df = pd.DataFrame(friedman_rows)
    wilcoxon_df = pd.DataFrame(w_rows)

    friedman_df.to_csv(RESULTS / "final_friedman_tests_full16_full.csv", index=False)
    wilcoxon_df[["test", "comparison", "left", "right", "n_blocks", "statistic", "delta_mean_f1", "p_value", "p_literal", "p_holm", "p_holm_literal", "significant_raw_0.05", "significant_holm_0.05"]].to_csv(
        RESULTS / "final_wilcoxon_holm_full16_full.csv", index=False
    )
    all16.to_csv(RESULTS / "final_wilcoxon_holm_all16_sensitivity_full.csv", index=False)

    print("=== Friedman ===")
    print(friedman_df[["test", "models", "n_blocks", "statistic", "p_literal", "significant_0.05"]].to_string(index=False))
    print("\n=== Wilcoxon (11 contrastes) + Holm ===")
    print(
        wilcoxon_df[
            ["comparison", "n_blocks", "statistic", "delta_mean_f1", "p_literal", "p_holm_literal", "significant_holm_0.05"]
        ].to_string(index=False)
    )
    print("\nArchivos escritos:")
    for name in (
        "final_friedman_tests_full16_full.csv",
        "final_wilcoxon_holm_full16_full.csv",
        "final_wilcoxon_holm_all16_sensitivity_full.csv",
    ):
        print(" -", RESULTS / name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
