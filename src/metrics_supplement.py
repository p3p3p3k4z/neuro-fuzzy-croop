#!/usr/bin/env python3
"""Suplemento ligero de métricas K-Fold del manuscrito COMIA 2027.

Reconstruye de forma determinista los modelos finales a partir de los
cromosomas/hiperparámetros ya persistidos en ``results/final_runs_full.json``
(sin repetir la búsqueda genética de ~60 h), entrena Random Forest en los 25
bloques ``fold x seed`` con el mismo protocolo Train/Val/Test y calcula, por
run, Accuracy, Macro F1, Weighted F1, Cohen kappa, MCC multiclase y la matriz
de confusión 22x22.

Antes de aceptar métricas nuevas se ejecuta una compuerta de fidelidad estricta
contra ``results/final_kfold_results_by_fold_full.csv``:

    |Delta Macro F1| <= 1e-3  y  |Delta Accuracy| <= 1e-3

Uso:
    uv run python src/metrics_supplement.py --smoke
    uv run python src/metrics_supplement.py --all
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anfis_pytorch import ANFISNetwork, train_anfis
from src.data_loader import FoldSplit, make_stratified_folds
from src.final_experiments import (
    _configure_torch_threads,
    _measure_inference_and_memory,
    _predict_torch,
    _prepare_rule_system,
    _seed_before_model_init,
)
from src.fis_sugeno import PureSugenoFIS
from src.ga_optimizer import build_ga_anfis_model
from src.mlp_standalone import (
    CropMLP,
    FlexibleANN,
    predict_classifier,
    train_classifier,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIDELITY_TOLERANCE = 1e-3
NUM_CLASSES = 22

GA_FAMILIES = ("GA+ANFIS", "GA+FIS", "GA+ANN")
SISTEMAS = ("A", "B", "C")


def _load_runs(path: Path) -> Dict[str, object]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "runs" not in data:
        raise ValueError(f"Checkpoint inesperado: {path}")
    return data


def _index_runs(runs: List[Dict[str, object]]) -> Dict[Tuple[str, int, int], Dict[str, object]]:
    out: Dict[Tuple[str, int, int], Dict[str, object]] = {}
    for run in runs:
        if "seed" not in run or "fold" not in run:
            # Aggregate audit records (e.g. Rule Ablation ABC) are not K-Fold runs.
            continue
        key = (str(run["model_key"]), int(run["seed"]), int(run["fold"]))
        out[key] = run
    return out


def _get(runs_idx: Dict[Tuple[str, int, int], Dict[str, object]], model_key: str, seed: int, fold: int) -> Dict[str, object]:
    key = (model_key, int(seed), int(fold))
    if key not in runs_idx:
        raise KeyError(f"Run histórico no encontrado para {key}")
    return runs_idx[key]


def _metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, object]:
    labels = np.arange(NUM_CLASSES)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred, labels=labels)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "per_class_f1": f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }


def _predict_model_key(split: FoldSplit, seed: int, model_key: str, model: object) -> np.ndarray:
    """Predict a reconstructed model on the outer Test split."""
    if model_key == "MLP Base" or model_key == "GA+ANN":
        return predict_classifier(model, split.X_test_scaled)
    if model_key.startswith("FIS Puro") or model_key.startswith("GA+FIS"):
        return model.predict(split.X_test)
    if model_key.startswith("ANFIS sin GA") or model_key.startswith("GA+ANFIS"):
        return _predict_torch(model, split.X_test)
    if model_key == "Decision Tree (34 hojas)":
        return model.predict(split.X_test)
    raise ValueError(f"model_key no reconocido: {model_key}")


def _reconstruct_block(
    split: FoldSplit,
    seed: int,
    runs_idx: Dict[Tuple[str, int, int], Dict[str, object]],
    timer: Optional[Dict[str, float]] = None,
) -> Dict[str, Dict[str, object]]:
    """Reconstruct the 15 historical models of one (fold, seed) block.

    Returns a mapping ``model_key -> {model, ...}``.  Models are returned so the
    caller can evaluate them and then release memory.  The function follows the
    exact seeding/constructor order of ``src/final_experiments.py``.
    """
    fold = int(split.fold)
    out: Dict[str, Dict[str, object]] = {}

    def _tick(label: str, t0: float) -> None:
        if timer is not None:
            timer[label] = timer.get(label, 0.0) + (time.perf_counter() - t0)

    # Rule systems are shared by FIS/ANFIS/GA+FIS/GA+ANFIS (same fold/seed).
    rules_by_system: Dict[str, Dict[str, object]] = {}
    for system in SISTEMAS:
        t0 = time.perf_counter()
        rules_by_system[system] = _prepare_rule_system(split, system, seed)
        _tick(f"rules_{system}", t0)

    # 1. MLP Base
    t0 = time.perf_counter()
    run = _get(runs_idx, "MLP Base", seed, fold)
    _seed_before_model_init(seed)
    mlp = CropMLP(in_features=7, num_classes=NUM_CLASSES)
    train_classifier(
        mlp, split.X_train_scaled, split.y_train,
        split.X_val_scaled, split.y_val,
        epochs=30, batch_size=32, lr=1e-3, weight_decay=1e-4, seed=seed,
    )
    out["MLP Base"] = {"model": mlp, "historical": run}
    _tick("MLP Base", t0)

    # 2. Decision Tree (34 hojas)
    t0 = time.perf_counter()
    run = _get(runs_idx, "Decision Tree (34 hojas)", seed, fold)
    dt = DecisionTreeClassifier(max_leaf_nodes=34, random_state=seed)
    dt.fit(split.X_train, split.y_train)
    out["Decision Tree (34 hojas)"] = {"model": dt, "historical": run}
    _tick("Decision Tree (34 hojas)", t0)

    # 3. FIS Puro A/B/C and ANFIS sin GA A/B/C (same rule base per system)
    for system in SISTEMAS:
        rules = rules_by_system[system]
        t0 = time.perf_counter()
        run = _get(runs_idx, f"FIS Puro ({system})", seed, fold)
        fis = PureSugenoFIS(
            num_terms=int(rules["num_terms"]),
            centers=rules["centers"],
            sigmas=rules["sigmas"],
            antecedent_terms=rules["antecedent_terms"],
            rule_classes=rules["rule_classes"],
            num_classes=NUM_CLASSES,
        )
        out[f"FIS Puro ({system})"] = {"model": fis, "historical": run}
        _tick(f"FIS Puro ({system})", t0)

    for system in SISTEMAS:
        rules = rules_by_system[system]
        t0 = time.perf_counter()
        run = _get(runs_idx, f"ANFIS sin GA ({system})", seed, fold)
        _seed_before_model_init(seed)
        anfis = ANFISNetwork(
            num_terms=int(rules["num_terms"]),
            antecedent_terms=rules["antecedent_terms"],
            rule_classes=rules["rule_classes"],
            init_centers=rules["centers"],
            init_sigmas=rules["sigmas"],
            num_classes=NUM_CLASSES,
            order=1,
        )
        train_anfis(
            anfis, split.X_train, split.y_train, split.X_val, split.y_val,
            epochs=30, batch_size=32, lr=0.01, weight_decay=1e-4, seed=seed,
        )
        out[f"ANFIS sin GA ({system})"] = {"model": anfis, "historical": run}
        _tick(f"ANFIS sin GA ({system})", t0)
        del anfis
        gc.collect()

    # 4. GA+ANN final model from stored architecture/hyperparameters
    t0 = time.perf_counter()
    run = _get(runs_idx, "GA+ANN", seed, fold)
    raw_units = str(run.get("units", "64"))
    units = tuple(int(u) for u in raw_units.split("x") if u.strip())
    if not units:
        units = (64,)
    activation = str(run.get("activation", "relu"))
    use_batchnorm = bool(int(run.get("use_batchnorm", 0)))
    dropout = float(run.get("dropout_rate_exact", run.get("dropout_rate", 0.0)))
    lr_ann = float(run.get("learning_rate_exact", run.get("learning_rate", 5e-3)))
    _seed_before_model_init(seed)
    ann = FlexibleANN(
        in_features=7, num_classes=NUM_CLASSES,
        units=units, activation=activation,
        use_batchnorm=use_batchnorm, dropout_rate=dropout,
    )
    train_classifier(
        ann, split.X_train_scaled, split.y_train,
        split.X_val_scaled, split.y_val,
        epochs=30, batch_size=32, lr=lr_ann, weight_decay=1e-4,
        seed=seed, drop_last=use_batchnorm,
    )
    out["GA+ANN"] = {"model": ann, "historical": run}
    _tick("GA+ANN", t0)
    del ann
    gc.collect()

    # 5. GA+FIS A/B/C from stored chromosome mask/MF geometry
    for system in SISTEMAS:
        rules = rules_by_system[system]
        t0 = time.perf_counter()
        run = _get(runs_idx, f"GA+FIS ({system})", seed, fold)
        centers = np.asarray(run["best_centers"], dtype=np.float32)
        sigmas = np.asarray(run["best_sigmas"], dtype=np.float32)
        mask = np.asarray(run["best_mask"], dtype=np.int64) > 0
        fis = PureSugenoFIS(
            num_terms=int(rules["num_terms"]),
            centers=centers,
            sigmas=sigmas,
            antecedent_terms=np.asarray(rules["antecedent_terms"])[mask],
            rule_classes=np.asarray(rules["rule_classes"])[mask],
            num_classes=NUM_CLASSES,
        )
        out[f"GA+FIS ({system})"] = {"model": fis, "historical": run}
        _tick(f"GA+FIS ({system})", t0)

    # 6. GA+ANFIS A/B/C final retraining from stored chromosome
    for system in SISTEMAS:
        rules = rules_by_system[system]
        t0 = time.perf_counter()
        run = _get(runs_idx, f"GA+ANFIS ({system})", seed, fold)
        centers = np.asarray(run["best_centers"], dtype=np.float32)
        sigmas = np.asarray(run["best_sigmas"], dtype=np.float32)
        mask = np.asarray(run["best_mask"], dtype=np.float32)
        batch_size = int(run.get("best_batch_size", 32))
        lr_ga = float(run.get("best_lr_exact", run.get("best_lr", 0.01)))
        wd_ga = float(run.get("best_weight_decay_exact", run.get("best_weight_decay", 1e-4)))
        model = build_ga_anfis_model(
            int(rules["num_terms"]),
            np.asarray(rules["antecedent_terms"]),
            np.asarray(rules["rule_classes"]),
            centers,
            sigmas,
            mask,
            NUM_CLASSES,
            freeze_premises=True,
        )
        train_anfis(
            model, split.X_train, split.y_train, split.X_val, split.y_val,
            epochs=30, batch_size=batch_size, lr=lr_ga,
            weight_decay=wd_ga, seed=seed,
        )
        out[f"GA+ANFIS ({system})"] = {"model": model, "historical": run}
        _tick(f"GA+ANFIS ({system})", t0)
        del model
        gc.collect()

    return out


def _train_rf(split: FoldSplit, seed: int) -> Dict[str, object]:
    """Train Random Forest with the same scaled protocol used in audits."""
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=300, random_state=seed, n_jobs=-1,
    )
    rf.fit(split.X_train_scaled, split.y_train)
    train_time = time.perf_counter() - t0
    test_pred = rf.predict(split.X_test_scaled)
    val_pred = rf.predict(split.X_val_scaled)
    inf_ms, mem_mb = _measure_inference_and_memory(
        rf.predict, split.X_test_scaled, model_obj=rf
    )
    n_leaves = int(sum(tree.get_n_leaves() for tree in rf.estimators_))
    n_nodes = int(sum(tree.tree_.node_count for tree in rf.estimators_))
    return {
        "model": rf,
        "test_pred": test_pred,
        "val_pred": val_pred,
        "train_time_s": float(train_time),
        "inference_ms": float(inf_ms),
        "memory_mb": float(mem_mb),
        "n_leaves": n_leaves,
        "n_nodes": n_nodes,
    }


def evaluate_block(
    split: FoldSplit,
    seed: int,
    runs_idx: Dict[Tuple[str, int, int], Dict[str, object]],
    collect: bool = True,
    run_cm: bool = True,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], Dict[str, np.ndarray], Dict[str, float]]:
    """Evaluate the 15 historical models + RF on one (fold, seed) block."""
    fold = int(split.fold)
    timer: Dict[str, float] = {}
    block_t0 = time.perf_counter()
    recon_t0 = time.perf_counter()
    models = _reconstruct_block(split, seed, runs_idx, timer=timer)
    reconstruct_s = time.perf_counter() - recon_t0

    metric_rows: List[Dict[str, object]] = []
    cm_by_run: Dict[str, np.ndarray] = {}
    fidelity_bad: List[str] = []

    ordered_keys = [
        "MLP Base",
        "Decision Tree (34 hojas)",
        "GA+ANN",
        "FIS Puro (A)",
        "ANFIS sin GA (A)",
        "GA+FIS (A)",
        "GA+ANFIS (A)",
        "FIS Puro (B)",
        "ANFIS sin GA (B)",
        "GA+FIS (B)",
        "GA+ANFIS (B)",
        "FIS Puro (C)",
        "ANFIS sin GA (C)",
        "GA+FIS (C)",
        "GA+ANFIS (C)",
    ]
    for model_key in ordered_keys:
        info = models[model_key]
        model = info["model"]
        hist = info["historical"]
        t_inf = time.perf_counter()
        y_pred = _predict_model_key(split, seed, model_key, model)
        elapsed_inf = time.perf_counter() - t_inf
        m = _metrics_from_pred(split.y_test, y_pred)
        hist_acc = float(hist["test_accuracy"])
        hist_f1 = float(hist["test_macro_f1"])
        delta_acc = abs(m["accuracy"] - hist_acc)
        delta_f1 = abs(m["macro_f1"] - hist_f1)
        per_class_hist = np.asarray(hist.get("test_per_class_f1", []), dtype=float)
        per_class_max = (
            float(np.max(np.abs(m["per_class_f1"] - per_class_hist)))
            if per_class_hist.shape == (NUM_CLASSES,)
            else float("nan")
        )
        fidelity_pass = bool(delta_acc <= FIDELITY_TOLERANCE and delta_f1 <= FIDELITY_TOLERANCE)
        if not fidelity_pass:
            fidelity_bad.append(
                f"{model_key} fold={fold} seed={seed}: "
                f"dAcc={delta_acc:.6f}, dF1={delta_f1:.6f} (tol {FIDELITY_TOLERANCE})"
            )
        run_key = str(hist.get("run_key", f"{model_key}|seed={seed}|fold={fold}"))
        row = {
            "model_key": model_key,
            "family": str(hist.get("family", model_key.split(" (")[0])),
            "system": hist.get("system"),
            "seed": int(seed),
            "fold": int(fold),
            "run_key": run_key,
            "n_classes": NUM_CLASSES,
            "test_accuracy": m["accuracy"],
            "test_macro_f1": m["macro_f1"],
            "test_weighted_f1": m["weighted_f1"],
            "kappa": m["kappa"],
            "mcc": m["mcc"],
            "historical_test_accuracy": hist_acc,
            "historical_test_macro_f1": hist_f1,
            "delta_accuracy": delta_acc,
            "delta_macro_f1": delta_f1,
            "delta_per_class_f1_max": per_class_max,
            "fidelity_pass": fidelity_pass,
            "elapsed_s": float(elapsed_inf),
        }
        metric_rows.append(row)
        if collect:
            cm_by_run[run_key] = m["confusion_matrix"].astype(np.int32)

    # Random Forest (new baseline, no historical K-Fold row)
    rf_info = _train_rf(split, seed)
    rf_model = rf_info["model"]
    y_pred_rf = rf_info["test_pred"]
    m_rf = _metrics_from_pred(split.y_test, y_pred_rf)
    m_rf_val = {
        "accuracy": float(accuracy_score(split.y_val, rf_info["val_pred"])),
        "macro_f1": float(f1_score(split.y_val, rf_info["val_pred"], labels=np.arange(NUM_CLASSES), average="macro", zero_division=0)),
    }
    rf_run_key = f"Random Forest|seed={seed}|fold={fold}"
    rf_row = {
        "model_key": "Random Forest",
        "family": "Random Forest",
        "system": None,
        "seed": int(seed),
        "fold": int(fold),
        "run_key": rf_run_key,
        "n_classes": NUM_CLASSES,
        "test_accuracy": m_rf["accuracy"],
        "test_macro_f1": m_rf["macro_f1"],
        "test_weighted_f1": m_rf["weighted_f1"],
        "val_accuracy": m_rf_val["accuracy"],
        "val_macro_f1": m_rf_val["macro_f1"],
        "kappa": m_rf["kappa"],
        "mcc": m_rf["mcc"],
        "train_time_s": rf_info["train_time_s"],
        "inference_ms_per_sample": rf_info["inference_ms"],
        "memory_mb": rf_info["memory_mb"],
        "n_trees": 300,
        "n_leaves_total": rf_info["n_leaves"],
        "n_nodes_total": rf_info["n_nodes"],
        "historical_test_accuracy": float("nan"),
        "historical_test_macro_f1": float("nan"),
        "delta_accuracy": float("nan"),
        "delta_macro_f1": float("nan"),
        "delta_per_class_f1_max": float("nan"),
        "fidelity_pass": True,
        "elapsed_s": float(rf_info["train_time_s"]),
    }
    metric_rows.append(rf_row)
    if collect:
        cm_by_run[rf_run_key] = m_rf["confusion_matrix"].astype(np.int32)
    if not run_cm:
        cm_by_run = {}

    elapsed = time.perf_counter() - block_t0
    stats = {
        "fold": fold,
        "seed": seed,
        "block_elapsed_s": float(elapsed),
        "reconstruct_s": float(reconstruct_s),
        "rf_time_s": float(rf_info["train_time_s"]),
        "fidelity_bad": fidelity_bad,
        **timer,
    }
    del models, rf_model, rf_info
    gc.collect()
    return metric_rows, [], cm_by_run, stats


def _norm_system(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, float) and pd.isna(value):
        return "-"
    text = str(value).strip()
    if text.lower() in ("", "nan", "none", "-", "null"):
        return "-"
    return text


def summarize_metrics(metrics_df: pd.DataFrame, rf_df: pd.DataFrame, historical_summary_path: Path) -> pd.DataFrame:
    """Build a 16-model summary CSV in the same conventions as the historical one.

    ``system`` is normalised to ``-`` for system-less baselines (MLP Base,
    Decision Tree, GA+ANN, Random Forest) so their 25 runs are matched
    correctly.  Random Forest is an ensemble of 300 trees: its leaf/node counts
    are reported in explicit ``n_leaves_total_*``/``n_nodes_total_*`` columns
    and are never labelled as active rules or trainable parameters.
    """
    hist = pd.read_csv(historical_summary_path)
    metrics_norm = metrics_df.copy()
    metrics_norm["_sys"] = metrics_norm.get("system", "-").map(_norm_system)
    rows: List[Dict[str, object]] = []
    for _, srow in hist.iterrows():
        family = str(srow["family"])
        system = _norm_system(srow.get("system"))
        sub = metrics_norm[
            (metrics_norm["family"].astype(str) == family)
            & (metrics_norm["_sys"] == system)
        ]
        rows.append({
            "family": family,
            "system": system if system != "-" else float("nan"),
            "n_runs": int(len(sub)),
            "test_accuracy_mean": float(sub["test_accuracy"].mean()),
            "test_accuracy_std": float(sub["test_accuracy"].std(ddof=0)),
            "test_macro_f1_mean": float(sub["test_macro_f1"].mean()),
            "test_macro_f1_std": float(sub["test_macro_f1"].std(ddof=0)),
            "test_weighted_f1_mean": float(sub["test_weighted_f1"].mean()),
            "test_weighted_f1_std": float(sub["test_weighted_f1"].std(ddof=0)),
            "kappa_mean": float(sub["kappa"].mean()),
            "kappa_std": float(sub["kappa"].std(ddof=0)),
            "mcc_mean": float(sub["mcc"].mean()),
            "mcc_std": float(sub["mcc"].std(ddof=0)),
            "val_accuracy_mean": float(srow.get("val_accuracy_mean", float("nan"))),
            "val_macro_f1_mean": float(srow.get("val_macro_f1_mean", float("nan"))),
            "active_rules_mean": float(srow.get("active_rules_mean", float("nan"))),
            "active_rules_std": float(srow.get("active_rules_std", float("nan"))),
            "trainable_params_mean": float(srow.get("trainable_params_mean", float("nan"))),
            "trainable_params_std": float(srow.get("trainable_params_std", float("nan"))),
            "inference_ms_per_sample_mean": float(srow.get("inference_ms_per_sample_mean", float("nan"))),
            "inference_ms_per_sample_std": float(srow.get("inference_ms_per_sample_std", float("nan"))),
            "memory_mb_mean": float(srow.get("memory_mb_mean", float("nan"))),
            "memory_mb_std": float(srow.get("memory_mb_std", float("nan"))),
        })
    # Random Forest summary (300 trees; leaves/nodes are structural, not rules/params).
    rows.append({
        "family": "Random Forest",
        "system": float("nan"),
        "n_runs": int(len(rf_df)),
        "test_accuracy_mean": float(rf_df["test_accuracy"].mean()),
        "test_accuracy_std": float(rf_df["test_accuracy"].std(ddof=0)),
        "test_macro_f1_mean": float(rf_df["test_macro_f1"].mean()),
        "test_macro_f1_std": float(rf_df["test_macro_f1"].std(ddof=0)),
        "test_weighted_f1_mean": float(rf_df["test_weighted_f1"].mean()),
        "test_weighted_f1_std": float(rf_df["test_weighted_f1"].std(ddof=0)),
        "kappa_mean": float(rf_df["kappa"].mean()),
        "kappa_std": float(rf_df["kappa"].std(ddof=0)),
        "mcc_mean": float(rf_df["mcc"].mean()),
        "mcc_std": float(rf_df["mcc"].std(ddof=0)),
        "val_accuracy_mean": float(rf_df["val_accuracy"].mean()),
        "val_macro_f1_mean": float(rf_df["val_macro_f1"].mean()),
        "active_rules_mean": float("nan"),
        "active_rules_std": float("nan"),
        "trainable_params_mean": float("nan"),
        "trainable_params_std": float("nan"),
        "inference_ms_per_sample_mean": float(rf_df["inference_ms_per_sample"].mean()),
        "inference_ms_per_sample_std": float(rf_df["inference_ms_per_sample"].std(ddof=0)),
        "memory_mb_mean": float(rf_df["memory_mb"].mean()),
        "memory_mb_std": float(rf_df["memory_mb"].std(ddof=0)),
        "train_time_s_mean": float(rf_df["train_time_s"].mean()),
        "train_time_s_std": float(rf_df["train_time_s"].std(ddof=0)),
        "n_trees": 300,
        "n_leaves_total_mean": float(rf_df["n_leaves_total"].mean()),
        "n_leaves_total_std": float(rf_df["n_leaves_total"].std(ddof=0)),
        "n_nodes_total_mean": float(rf_df["n_nodes_total"].mean()),
        "n_nodes_total_std": float(rf_df["n_nodes_total"].std(ddof=0)),
    })
    return pd.DataFrame(rows)


def save_outputs(
    metrics_df: pd.DataFrame,
    rf_df: pd.DataFrame,
    cm_by_run: Dict[str, np.ndarray],
    out_dir: Path,
    historical_summary_path: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "final_kfold_metrics_full.csv"
    metrics_df.to_csv(metrics_path, index=False)
    rf_path = out_dir / "final_rf_kfold_full.csv"
    rf_df.to_csv(rf_path, index=False)

    # Aggregate confusion matrix artifact + per-run compressed npz.
    cm_keys = list(cm_by_run.keys())
    if cm_keys:
        np.savez_compressed(
            out_dir / "final_confusion_matrices_full.npz",
            run_keys=np.asarray(cm_keys),
            matrices=np.stack([cm_by_run[k] for k in cm_keys], axis=0).astype(np.int32),
        )
        # Long aggregate matrix for quick inspection / paper traceability.
        agg_rows = []
        for run_key in cm_keys:
            parts = run_key.split("|")
            model_key = parts[0]
            cm = cm_by_run[run_key]
            for i in range(NUM_CLASSES):
                for j in range(NUM_CLASSES):
                    c = int(cm[i, j])
                    if c:
                        agg_rows.append({"model_key": model_key, "y_true": i, "y_pred": j, "count": c})
        pd.DataFrame(agg_rows).to_csv(
            out_dir / "final_confusion_matrices_aggregate_full.csv", index=False
        )

    summary = summarize_metrics(metrics_df, rf_df, historical_summary_path)
    summary.to_csv(out_dir / "final_metrics_summary_full.csv", index=False)


def run_smoke() -> int:
    _configure_torch_threads()
    runs_data = _load_runs(RESULTS_DIR / "final_runs_full.json")
    runs_idx = _index_runs(runs_data["runs"])
    folds, le = make_stratified_folds(n_splits=5, seed=42, scale=True)
    split = next(f for f in folds if f.fold == 1)
    print("=== Smoke test: fold=1, seed=10 ===", flush=True)
    t0 = time.perf_counter()
    rows, _, cm_by_run, stats = evaluate_block(split, 10, runs_idx)
    elapsed = time.perf_counter() - t0
    df = pd.DataFrame(rows)
    cols = ["model_key", "test_accuracy", "historical_test_accuracy", "delta_accuracy",
            "test_macro_f1", "historical_test_macro_f1", "delta_macro_f1",
            "delta_per_class_f1_max", "kappa", "mcc", "fidelity_pass"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nBlock elapsed: {elapsed:.2f} s (reconstruct {stats['reconstruct_s']:.2f} s, RF {stats['rf_time_s']:.2f} s)")
    print("Model timings:", {k: round(v, 2) for k, v in stats.items() if k not in ("fold", "seed", "block_elapsed_s", "reconstruct_s", "rf_time_s", "fidelity_bad")})
    print("Max |delta Accuracy|:", float(df["delta_accuracy"].dropna().max()))
    print("Max |delta Macro F1| :", float(df["delta_macro_f1"].dropna().max()))
    print("Max per-class F1 diff:", float(df["delta_per_class_f1_max"].dropna().max()))
    if stats["fidelity_bad"]:
        print("FIDELITY FAILED:")
        for msg in stats["fidelity_bad"]:
            print("  -", msg)
        return 1
    print("FIDELITY GATE: PASS (tol=1e-3)")
    out_path = Path("/tmp/opencode/smoke_metrics_fold1_seed10.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    # Save RF row separately too
    df[df["model_key"] == "Random Forest"].to_csv(
        out_path.with_name("smoke_rf_fold1_seed10.csv"), index=False
    )
    print(f"Smoke metrics saved -> {out_path}")
    return 0


def run_all() -> int:
    _configure_torch_threads()
    runs_data = _load_runs(RESULTS_DIR / "final_runs_full.json")
    runs_idx = _index_runs(runs_data["runs"])
    folds, le = make_stratified_folds(n_splits=5, seed=42, scale=True)
    seeds = (10, 20, 30, 40, 50)
    all_rows: List[Dict[str, object]] = []
    all_cm: Dict[str, np.ndarray] = {}
    block_stats: List[Dict[str, object]] = []
    t_all = time.perf_counter()
    for split in folds:
        for seed in seeds:
            t0 = time.perf_counter()
            rows, _, cm, stats = evaluate_block(split, seed, runs_idx)
            elapsed = time.perf_counter() - t0
            print(
                f"[block fold={split.fold} seed={seed}] {elapsed:.1f}s "
                f"(recon {stats['reconstruct_s']:.1f}s, RF {stats['rf_time_s']:.1f}s) "
                f"fidelity={'PASS' if not stats['fidelity_bad'] else 'FAIL'}",
                flush=True,
            )
            if stats["fidelity_bad"]:
                print("FIDELITY FAILED; aborting before writing artifacts:", file=sys.stderr)
                for msg in stats["fidelity_bad"]:
                    print("  -", msg, file=sys.stderr)
                return 1
            all_rows.extend(rows)
            all_cm.update(cm)
            block_stats.append({k: v for k, v in stats.items() if k != "fidelity_bad"})
    total_elapsed = time.perf_counter() - t_all
    metrics_df = pd.DataFrame(all_rows)
    metrics_df["family"] = metrics_df["family"].astype(str)
    # Preserve NaN system (not string "nan") for RF
    metrics_df["system"] = metrics_df["system"].where(metrics_df["system"].notna(), None)
    rf_df = metrics_df[metrics_df["model_key"] == "Random Forest"].copy().reset_index(drop=True)
    metrics_df = metrics_df[metrics_df["model_key"] != "Random Forest"].copy().reset_index(drop=True)
    # Write combined metrics + separate RF per-run artifact
    save_outputs(metrics_df, rf_df, all_cm, RESULTS_DIR, RESULTS_DIR / "final_summary_mean_std_full.csv")
    # Combined per-run table (15 + RF = 400 rows) for convenience
    combined = pd.concat([metrics_df, rf_df], ignore_index=True)
    combined.to_csv(RESULTS_DIR / "final_kfold_metrics_all16_full.csv", index=False)
    # Block timings audit
    pd.DataFrame(block_stats).to_csv(RESULTS_DIR / "final_metrics_supplement_timings_full.csv", index=False)
    print(f"\nAll blocks done: {total_elapsed:.1f}s total; 400 runs (15x25 + RFx25)")
    print("Max historical |delta Accuracy|:", float(metrics_df["delta_accuracy"].max()))
    print("Max historical |delta Macro F1| :", float(metrics_df["delta_macro_f1"].max()))
    print("FIDELITY GATE: PASS (all 375 historical runs, tol=1e-3)")
    print("Artifacts:")
    for name in (
        "final_kfold_metrics_full.csv",
        "final_rf_kfold_full.csv",
        "final_kfold_metrics_all16_full.csv",
        "final_metrics_summary_full.csv",
        "final_confusion_matrices_full.npz",
        "final_confusion_matrices_aggregate_full.csv",
        "final_metrics_supplement_timings_full.csv",
    ):
        print(" -", RESULTS_DIR / name)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--smoke", action="store_true", help="Un solo bloque fold=1 seed=10 con compuerta estricta")
    group.add_argument("--all", action="store_true", help="Los 25 bloques fold x seed (15 modelos + RF)")
    args = parser.parse_args(argv)
    if args.smoke:
        return run_smoke()
    return run_all()


if __name__ == "__main__":
    raise SystemExit(main())
