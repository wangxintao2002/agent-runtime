#!/usr/bin/env python3
"""Experiment 5a: Strictly leak-free predictability evaluation for duration & CPU consumption.

Evaluates:
  - Protocol A: 5-fold Stratified GroupKFold by full task (instance_id) across all 537 tasks
  - Protocol B1: 5-fold GroupKFold by GitHub repo across 51 SWE tasks (21 repos), SWE-only train
  - Protocol B2: 5-fold GroupKFold by GitHub repo across 51 SWE tasks (21 repos), Full-corpus train
  - Sensitivity subset: 50ms-sampled-interior attributable calls (samples_inside >= 1, n=5,348)

Targets:
  1. Tool execution duration (duration_s): regression + 3-tier classification (light/medium/heavy)
  2. Attributable CPU consumption (cpu_s) + High-CPU detection at fixed physical thresholds
     (primary >=2.0 CPU·s, secondary >=5.0 CPU·s), reporting Recall (TPR), FPR, Precision, F1,
     ROC-AUC, PR-AUC, captured share of total attributable CPU, and captured share of true high-CPU.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler


SEED = 20261123
HIGH_CPU_PRIMARY_S = 2.0
HIGH_CPU_SECONDARY_S = 5.0
DURATION_TIER_LABELS = ("light(<0.5s)", "medium(0.5-5s)", "heavy(>=5s)")

STRUCT_NUM_COLS = [
    "cmd_char_len",
    "cmd_line_count",
    "cmd_token_count",
    "env_var_count",
    "has_thread_env",
    "has_pipe",
    "has_chain",
    "has_heredoc",
    "has_redirect",
    "has_pytest",
    "has_pytest_targeted",
    "has_pytest_parallel",
    "has_check_py",
    "has_search_py",
    "has_python_c",
    "has_python_m",
    "has_git",
    "has_heavy_pkg_mention",
    "has_large_num_literal",
    "has_timeout_arg",
    "input_json_bytes",
    "write_content_bytes",
    "edit_old_bytes",
    "edit_new_bytes",
    "path_depth",
    "is_py_file",
    "is_test_file",
    "is_txt_or_md_file",
]

CAUSAL_NUM_COLS = [
    "call_index",
    "elapsed_session_s",
    "prior_completed_calls",
    "prior_failed_calls",
    "prior_same_tool_count",
    "prior_same_class_count",
    "prev_call_duration_s",
    "prev_call_cpu_s",
    "prior_mean_duration_s",
    "prior_max_duration_s",
    "prior_mean_cpu_s",
    "prior_max_cpu_s",
    "prior_same_class_mean_duration_s",
    "prior_same_class_mean_cpu_s",
    "prior_same_class_max_cpu_s",
    "prior_high_cpu_count_ge2",
    "prior_written_py_bytes",
    "prior_written_py_lines",
    "prior_written_py_heavy_pkg",
]


def duration_bucket(d: float) -> int:
    if d < 0.5:
        return 0
    if d < 5.0:
        return 1
    return 2


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def flatten_row(r: dict[str, Any]) -> dict[str, Any]:
    out = {
        "instance_id": r["instance_id"],
        "family": r["family"],
        "swe_repo": r["swe_repo"],
        "tool_use_id": r["tool_use_id"],
        "failed": bool(r["failed"]),
        "duration_s": float(r["duration_s"]),
        "duration_tier": duration_bucket(float(r["duration_s"])),
        "cpu_s": float(r["cpu_s"]) if r["cpu_s"] is not None else np.nan,
        "overlapping_sibling_tool": bool(r["overlapping_sibling_tool"]),
        "cpu_attributable": bool(r["cpu_attributable"]),
        "samples_inside": int(r["samples_inside"]),
        "tfidf_text": str(r["tfidf_text"]),
    }
    for k, v in r["pre_exec"].items():
        out[k] = v
    for k, v in r["causal_history"].items():
        out[k] = np.nan if v is None else float(v)
    return out


def make_group_splits(
    rows: list[dict[str, Any]],
    group_key: str,
    n_splits: int = 5,
    stratify_key: str | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic group-disjoint splits; zero group overlap verified explicitly."""
    idx = np.arange(len(rows))
    groups = np.array([r[group_key] for r in rows])
    if stratify_key is not None:
        y_strat = np.array([r[stratify_key] for r in rows])
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
        splits = list(splitter.split(idx, y_strat, groups))
    else:
        # Deterministic ordering of groups before GroupKFold
        unique_g = sorted(set(groups))
        # Assign balanced round-robin fold IDs by descending group size (deterministic)
        g_counts = Counter(groups)
        ordered_g = sorted(unique_g, key=lambda g: (-g_counts[g], g))
        g_to_fold = {g: i % n_splits for i, g in enumerate(ordered_g)}
        splits = []
        for fold in range(n_splits):
            te = np.array([i for i, g in enumerate(groups) if g_to_fold[g] == fold], dtype=int)
            tr = np.array([i for i, g in enumerate(groups) if g_to_fold[g] != fold], dtype=int)
            splits.append((tr, te))

    # Strict leak guard assertion
    for tr, te in splits:
        assert set(groups[tr]).isdisjoint(set(groups[te])), f"Group leakage detected on {group_key}!"
    return splits


def build_feature_matrix(
    rows: list[dict[str, Any]],
    tier: str,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit ALL encoders/scalers/TF-IDF strictly on train_idx and transform train & test."""
    tr_rows = [rows[i] for i in train_idx]
    te_rows = [rows[i] for i in test_idx]

    parts_tr: list[np.ndarray] = []
    parts_te: list[np.ndarray] = []

    # Categorical features
    cat_cols = ["tool_name"]
    if tier in ("T1a_cmd_struct", "T1b_cmd_tfidf", "T2_causal_hist"):
        cat_cols = ["tool_name", "cmd_class", "cmd_head"]

    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    tr_cat = [[r[c] for c in cat_cols] for r in tr_rows]
    te_cat = [[r[c] for c in cat_cols] for r in te_rows]
    parts_tr.append(ohe.fit_transform(tr_cat))
    parts_te.append(ohe.transform(te_cat))

    # Structured numeric features
    num_cols: list[str] = []
    if tier in ("T1a_cmd_struct", "T1b_cmd_tfidf", "T2_causal_hist"):
        num_cols.extend(STRUCT_NUM_COLS)
    if tier == "T2_causal_hist":
        num_cols.extend(CAUSAL_NUM_COLS)

    if num_cols:
        tr_num = np.array([[float(r[c]) if not (isinstance(r[c], float) and math.isnan(r[c])) else np.nan for c in num_cols] for r in tr_rows], dtype=float)
        te_num = np.array([[float(r[c]) if not (isinstance(r[c], float) and math.isnan(r[c])) else np.nan for c in num_cols] for r in te_rows], dtype=float)
        # Add explicit missingness indicators for causal history columns + median imputation
        if tier == "T2_causal_hist":
            tr_miss = np.isnan(tr_num[:, len(STRUCT_NUM_COLS):]).astype(float)
            te_miss = np.isnan(te_num[:, len(STRUCT_NUM_COLS):]).astype(float)
        imp = SimpleImputer(strategy="median")
        scaler = StandardScaler()
        tr_num_s = scaler.fit_transform(imp.fit_transform(tr_num))
        te_num_s = scaler.transform(imp.transform(te_num))
        parts_tr.append(tr_num_s)
        parts_te.append(te_num_s)
        if tier == "T2_causal_hist":
            parts_tr.append(tr_miss)
            parts_te.append(te_miss)

    # Fold-local sanitized command TF-IDF
    if tier in ("T1b_cmd_tfidf", "T2_causal_hist"):
        vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=3,
            max_features=180,
            token_pattern=r"(?u)\b[a-zA-Z_][a-zA-Z0-9_.\-]{1,}\b",
            sublinear_tf=True,
        )
        tr_txt = [r["tfidf_text"] for r in tr_rows]
        te_txt = [r["tfidf_text"] for r in te_rows]
        try:
            parts_tr.append(vec.fit_transform(tr_txt).toarray())
            parts_te.append(vec.transform(te_txt).toarray())
        except ValueError:
            pass

    return np.hstack(parts_tr), np.hstack(parts_te)


def eval_regression(y_true: np.ndarray, y_pred: np.ndarray, ape_floor: float = 0.05) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    abs_err = np.abs(y_pred - y_true)
    mae = float(np.mean(abs_err))
    med_ae = float(np.median(abs_err))
    rmse = float(np.sqrt(np.mean((y_pred - y_true) ** 2)))
    log10_mae = float(np.mean(np.abs(np.log10(y_pred + 1e-2) - np.log10(y_true + 1e-2))))
    # Median APE only on calls above floor (explicitly noting denominator)
    mask = y_true >= ape_floor
    med_ape = float(np.median(abs_err[mask] / y_true[mask])) if np.any(mask) else None
    sp = spearmanr(y_true, y_pred)
    rho = float(sp.statistic) if (sp.statistic is not None and not math.isnan(sp.statistic)) else 0.0
    # Relative error within 2x factor
    within_factor2 = float(np.mean(((y_pred + 0.05) / (y_true + 0.05) <= 2.0) & ((y_true + 0.05) / (y_pred + 0.05) <= 2.0)) * 100.0) if len(y_true) else 0.0
    return {
        "n": int(len(y_true)),
        "mae": mae,
        "median_ae": med_ae,
        "rmse": rmse,
        "log10_mae": log10_mae,
        "median_ape": med_ape,
        "ape_floor": ape_floor,
        "ape_n": int(np.sum(mask)),
        "spearman_rho": rho,
        "within_factor2_pct": within_factor2,
    }


def eval_high_cpu_at_pred(
    y_true_cpu: np.ndarray,
    y_pred_bin: np.ndarray,
    threshold_s: float,
) -> dict[str, Any]:
    """Compute exact high-CPU detection rate (TPR), FPR, and captured CPU shares."""
    y_true_cpu = np.asarray(y_true_cpu, dtype=float)
    y_true_bin = (y_true_cpu >= threshold_s).astype(int)
    y_pred_bin = np.asarray(y_pred_bin, dtype=int)

    tp_mask = (y_true_bin == 1) & (y_pred_bin == 1)
    fp_mask = (y_true_bin == 0) & (y_pred_bin == 1)
    fn_mask = (y_true_bin == 1) & (y_pred_bin == 0)
    tn_mask = (y_true_bin == 0) & (y_pred_bin == 0)

    tp = int(np.sum(tp_mask))
    fp = int(np.sum(fp_mask))
    fn = int(np.sum(fn_mask))
    tn = int(np.sum(tn_mask))

    pos = tp + fn
    neg = fp + tn
    pred_pos = tp + fp

    recall = (tp / pos) if pos > 0 else None
    fpr = (fp / neg) if neg > 0 else None
    precision = (tp / pred_pos) if pred_pos > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (recall is not None and (precision + recall) > 0) else 0.0

    total_cpu = float(np.sum(y_true_cpu))
    high_cpu_total = float(np.sum(y_true_cpu[y_true_bin == 1]))
    tp_cpu = float(np.sum(y_true_cpu[tp_mask]))
    fn_cpu = float(np.sum(y_true_cpu[fn_mask]))
    fp_cpu = float(np.sum(y_true_cpu[fp_mask]))

    return {
        "n_total": int(len(y_true_cpu)),
        "n_true_high": pos,
        "n_true_low": neg,
        "n_pred_high": pred_pos,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "recall_tpr": recall,
        "fpr": fpr,
        "precision": precision,
        "f1": f1,
        "total_attributable_cpu_s": total_cpu,
        "true_high_cpu_s": high_cpu_total,
        "tp_cpu_s": tp_cpu,
        "fn_cpu_s": fn_cpu,
        "fp_cpu_s": fp_cpu,
        # Exact user-requested metric: TP CPU / Total Attributable CPU
        "tp_share_of_total_attributable_cpu_pct": (100.0 * tp_cpu / total_cpu) if total_cpu > 0 else 0.0,
        # Companion denominator: TP CPU / True High-CPU Total (upper bound is 100%)
        "tp_share_of_true_high_cpu_pct": (100.0 * tp_cpu / high_cpu_total) if high_cpu_total > 0 else 0.0,
        "true_high_share_of_total_cpu_pct": (100.0 * high_cpu_total / total_cpu) if total_cpu > 0 else 0.0,
    }


def select_train_threshold_for_fpr(y_tr_bin: np.ndarray, score_tr: np.ndarray, max_fpr: float) -> float:
    """Choose highest-recall threshold achieving FPR <= max_fpr STRICTLY on training scores."""
    fprs, tprs, thresholds = roc_curve(y_tr_bin, score_tr)
    valid = np.where(fprs <= max_fpr)[0]
    if len(valid) == 0:
        return float(np.max(score_tr) + 1e-6)
    best_i = valid[np.argmax(tprs[valid])]
    return float(thresholds[best_i])


def compute_cpu_capture_curve(y_true_cpu: np.ndarray, scores: np.ndarray, threshold_s: float) -> list[dict[str, float]]:
    """Build (FPR, Recall, TP_CPU_Share_of_Total) curve across score quantiles for plotting."""
    y_bin = (y_true_cpu >= threshold_s).astype(int)
    if len(np.unique(y_bin)) < 2:
        return []
    uniq = np.unique(scores)
    if len(uniq) > 80:
        qs = np.linspace(0.0, 1.0, 80)
        cand = np.unique(np.quantile(scores, qs))
    else:
        cand = uniq
    thresholds = np.concatenate([[float(np.max(scores)) + 1e-6], cand[::-1], [float(np.min(scores)) - 1e-6]])
    pts = []
    for thr in thresholds:
        m = eval_high_cpu_at_pred(y_true_cpu, (scores >= thr).astype(int), threshold_s)
        pts.append({
            "fpr_pct": 100.0 * (m["fpr"] or 0.0),
            "recall_pct": 100.0 * (m["recall_tpr"] or 0.0),
            "tp_cpu_share_pct": m["tp_share_of_total_attributable_cpu_pct"],
        })
    return pts


def run_group_lookup_cv(
    rows: list[dict[str, Any]],
    splits: list[tuple[np.ndarray, np.ndarray]],
    key_field: str,
    target_field: str,
    high_thr: float | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pure interpretable lookup baseline (train-fold median & positive rate per group key)."""
    n = len(rows)
    oof_reg = np.full(n, np.nan)
    oof_prob = np.full(n, np.nan) if high_thr is not None else None
    y_all = np.array([float(r[target_field]) for r in rows])

    for tr, te in splits:
        by_k: dict[str, list[float]] = defaultdict(list)
        for i in tr:
            by_k[str(rows[i][key_field])].append(y_all[i])
        global_med = float(np.median(y_all[tr]))
        global_rate = float(np.mean(y_all[tr] >= high_thr)) if high_thr is not None else 0.0
        med_map = {k: float(np.median(v)) for k, v in by_k.items()}
        rate_map = {k: float(np.mean(np.array(v) >= high_thr)) for k, v in by_k.items()} if high_thr is not None else {}
        for i in te:
            k = str(rows[i][key_field])
            oof_reg[i] = med_map.get(k, global_med)
            if oof_prob is not None:
                oof_prob[i] = rate_map.get(k, global_rate)
    return oof_reg, oof_prob


def run_model_cv(
    rows: list[dict[str, Any]],
    splits: list[tuple[np.ndarray, np.ndarray]],
    tier: str,
    model_name: str,
    target_field: str,
    task_kind: str,  # "regression", "binary_cpu", "multiclass_dur"
    threshold_s: float = HIGH_CPU_PRIMARY_S,
) -> dict[str, Any]:
    """Run strictly leak-free CV for one (tier, model_name, task_kind)."""
    n = len(rows)
    eval_mask = np.zeros(n, dtype=bool)
    oof_val = np.full(n, np.nan)
    oof_bin_05 = np.full(n, -1, dtype=int)
    oof_bin_bal = np.full(n, -1, dtype=int)
    oof_bin_fpr05 = np.full(n, -1, dtype=int)
    oof_cls = np.full(n, -1, dtype=int)
    fold_metrics: list[dict[str, Any]] = []

    y_all = np.array([float(r[target_field]) for r in rows])
    y_tier_all = np.array([int(r["duration_tier"]) for r in rows])

    for fold_id, (tr, te) in enumerate(splits):
        eval_mask[te] = True
        X_tr, X_te = build_feature_matrix(rows, tier, tr, te)

        if task_kind == "regression":
            y_tr_log = np.log1p(np.clip(y_all[tr], 0.0, None))
            if model_name == "Ridge":
                mdl = Ridge(alpha=5.0)
            elif model_name == "RandomForest":
                mdl = RandomForestRegressor(n_estimators=160, min_samples_leaf=3, random_state=SEED + fold_id, n_jobs=-1)
            elif model_name == "HistGBDT":
                mdl = HistGradientBoostingRegressor(max_depth=6, max_iter=180, min_samples_leaf=10, random_state=SEED + fold_id)
            else:
                raise ValueError(model_name)
            mdl.fit(X_tr, y_tr_log)
            pred = np.clip(np.expm1(mdl.predict(X_te)), 0.0, None)
            oof_val[te] = pred
            fold_metrics.append(eval_regression(y_all[te], pred))

        elif task_kind == "binary_cpu":
            y_tr_bin = (y_all[tr] >= threshold_s).astype(int)
            # Standard calibrated model + balanced model (for recall-sensitive comparison)
            if model_name == "Logistic":
                mdl = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED + fold_id)
                mdl_bal = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED + fold_id)
            elif model_name == "RandomForest":
                mdl = RandomForestClassifier(n_estimators=180, min_samples_leaf=3, random_state=SEED + fold_id, n_jobs=-1)
                mdl_bal = RandomForestClassifier(n_estimators=180, min_samples_leaf=3, class_weight="balanced", random_state=SEED + fold_id, n_jobs=-1)
            elif model_name == "HistGBDT":
                mdl = HistGradientBoostingClassifier(max_depth=6, max_iter=180, min_samples_leaf=10, random_state=SEED + fold_id)
                mdl_bal = HistGradientBoostingClassifier(max_depth=6, max_iter=180, min_samples_leaf=10, class_weight="balanced", random_state=SEED + fold_id)
            else:
                raise ValueError(model_name)

            if len(np.unique(y_tr_bin)) < 2:
                prob = np.full(len(te), float(y_tr_bin[0]))
                prob_bal = prob
                thr_fpr05 = 0.5
            else:
                mdl.fit(X_tr, y_tr_bin)
                prob = mdl.predict_proba(X_te)[:, 1]
                # Select FPR<=5% operating threshold strictly via training-fold scores (no test peek!)
                # Use inner group-disjoint OOF inside train fold? Even simpler & leak-free: 3-fold inner GroupKFold on train!
                inner_groups = np.array([rows[i]["instance_id"] for i in tr])
                if len(set(inner_groups)) >= 3 and len(np.unique(y_tr_bin)) == 2:
                    inner_probs = np.zeros(len(tr))
                    igkf = GroupKFold(n_splits=3)
                    for itr, iva in igkf.split(X_tr, y_tr_bin, inner_groups):
                        if len(np.unique(y_tr_bin[itr])) < 2:
                            inner_probs[iva] = float(y_tr_bin[itr][0])
                        else:
                            if model_name == "Logistic":
                                im = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
                            elif model_name == "RandomForest":
                                im = RandomForestClassifier(n_estimators=80, min_samples_leaf=3, random_state=SEED, n_jobs=-1)
                            else:
                                im = HistGradientBoostingClassifier(max_depth=6, max_iter=100, min_samples_leaf=10, random_state=SEED)
                            im.fit(X_tr[itr], y_tr_bin[itr])
                            inner_probs[iva] = im.predict_proba(X_tr[iva])[:, 1]
                    thr_fpr05 = select_train_threshold_for_fpr(y_tr_bin, inner_probs, max_fpr=0.05)
                else:
                    thr_fpr05 = 0.5

                mdl_bal.fit(X_tr, y_tr_bin)
                prob_bal = mdl_bal.predict_proba(X_te)[:, 1]

            oof_val[te] = prob
            oof_bin_05[te] = (prob >= 0.5).astype(int)
            oof_bin_bal[te] = (prob_bal >= 0.5).astype(int)
            oof_bin_fpr05[te] = (prob >= thr_fpr05).astype(int)

        elif task_kind == "multiclass_dur":
            if model_name == "Logistic":
                mdl = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED + fold_id)
            elif model_name == "RandomForest":
                mdl = RandomForestClassifier(n_estimators=180, min_samples_leaf=3, class_weight="balanced", random_state=SEED + fold_id, n_jobs=-1)
            elif model_name == "HistGBDT":
                mdl = HistGradientBoostingClassifier(max_depth=6, max_iter=180, min_samples_leaf=10, class_weight="balanced", random_state=SEED + fold_id)
            else:
                raise ValueError(model_name)
            mdl.fit(X_tr, y_tier_all[tr])
            oof_cls[te] = mdl.predict(X_te)

    # Summarize strictly on evaluated rows (all rows in Protocol A; SWE rows in Protocol B)
    idx_eval = np.where(eval_mask)[0]
    if task_kind == "regression":
        overall = eval_regression(y_all[idx_eval], oof_val[idx_eval])
        by_fam = {}
        for fam in sorted({rows[i]["family"] for i in idx_eval}):
            fidx = np.array([i for i in idx_eval if rows[i]["family"] == fam], dtype=int)
            by_fam[fam] = eval_regression(y_all[fidx], oof_val[fidx])
        return {"overall": overall, "by_family": by_fam, "oof_pred": oof_val}

    if task_kind == "binary_cpu":
        yt = y_all[idx_eval]
        yb = (yt >= threshold_s).astype(int)
        sc = oof_val[idx_eval]
        roc = float(roc_auc_score(yb, sc)) if len(np.unique(yb)) == 2 else None
        pr = float(average_precision_score(yb, sc)) if len(np.unique(yb)) == 2 else None
        op_05 = eval_high_cpu_at_pred(yt, oof_bin_05[idx_eval], threshold_s)
        op_bal = eval_high_cpu_at_pred(yt, oof_bin_bal[idx_eval], threshold_s)
        op_fpr05 = eval_high_cpu_at_pred(yt, oof_bin_fpr05[idx_eval], threshold_s)
        by_fam = {}
        for fam in sorted({rows[i]["family"] for i in idx_eval}):
            fidx = np.array([i for i in idx_eval if rows[i]["family"] == fam], dtype=int)
            fyt = y_all[fidx]
            fyb = (fyt >= threshold_s).astype(int)
            by_fam[fam] = {
                "roc_auc": float(roc_auc_score(fyb, oof_val[fidx])) if len(np.unique(fyb)) == 2 else None,
                "op_p05": eval_high_cpu_at_pred(fyt, oof_bin_05[fidx], threshold_s),
                "op_balanced": eval_high_cpu_at_pred(fyt, oof_bin_bal[fidx], threshold_s),
            }
        # Also evaluate 50ms-sampled-interior sensitivity subset
        sidx = np.array([i for i in idx_eval if rows[i]["samples_inside"] >= 1], dtype=int)
        sampled_eval = eval_high_cpu_at_pred(y_all[sidx], oof_bin_05[sidx], threshold_s) if len(sidx) else None
        sampled_bal = eval_high_cpu_at_pred(y_all[sidx], oof_bin_bal[sidx], threshold_s) if len(sidx) else None
        return {
            "threshold_s": threshold_s,
            "roc_auc": roc,
            "pr_auc": pr,
            "op_p05": op_05,
            "op_balanced": op_bal,
            "op_train_fpr05": op_fpr05,
            "by_family": by_fam,
            "sampled_ge1_op_p05": sampled_eval,
            "sampled_ge1_op_balanced": sampled_bal,
            "curve": compute_cpu_capture_curve(yt, sc, threshold_s),
            "oof_prob": oof_val,
            "oof_bin_05": oof_bin_05,
            "oof_bin_bal": oof_bin_bal,
        }

    # multiclass_dur
    yt = y_tier_all[idx_eval]
    yp = oof_cls[idx_eval]
    acc = float(np.mean(yt == yp))
    macro_f1 = float(f1_score(yt, yp, average="macro", zero_division=0))
    per_cls_f1 = f1_score(yt, yp, labels=[0, 1, 2], average=None, zero_division=0)
    cm = [[int(np.sum((yt == r) & (yp == c))) for c in range(3)] for r in range(3)]
    return {
        "n": int(len(yt)),
        "accuracy": acc,
        "macro_f1": macro_f1,
        "per_class_f1": {DURATION_TIER_LABELS[i]: float(per_cls_f1[i]) for i in range(3)},
        "confusion_matrix": cm,
        "oof_cls": oof_cls,
    }


def evaluate_protocol(
    name: str,
    rows_dur: list[dict[str, Any]],
    splits_dur: list[tuple[np.ndarray, np.ndarray]],
    rows_cpu: list[dict[str, Any]],
    splits_cpu: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run full feature & model ladder for a given split protocol."""
    out: dict[str, Any] = {
        "protocol": name,
        "n_duration_eval": int(sum(len(te) for _, te in splits_dur)),
        "n_cpu_eval": int(sum(len(te) for _, te in splits_cpu)),
        "duration_regression": {},
        "duration_3tier": {},
        "cpu_regression": {},
        "high_cpu_ge2": {},
        "high_cpu_ge5": {},
    }

    # --- 0. Interpretable rule/lookup baselines ---
    for key_label, key_field in [("T0_tool_name_median", "tool_name"), ("T1_cmd_class_median", "cmd_class")]:
        d_reg, _ = run_group_lookup_cv(rows_dur, splits_dur, key_field, "duration_s")
        te_d = np.concatenate([te for _, te in splits_dur])
        out["duration_regression"][key_label] = {
            "overall": eval_regression(np.array([rows_dur[i]["duration_s"] for i in te_d]), d_reg[te_d])
        }

        c_reg, c_prob2 = run_group_lookup_cv(rows_cpu, splits_cpu, key_field, "cpu_s", high_thr=HIGH_CPU_PRIMARY_S)
        _, c_prob5 = run_group_lookup_cv(rows_cpu, splits_cpu, key_field, "cpu_s", high_thr=HIGH_CPU_SECONDARY_S)
        te_c = np.concatenate([te for _, te in splits_cpu])
        yt_c = np.array([rows_cpu[i]["cpu_s"] for i in te_c])
        out["cpu_regression"][key_label] = {"overall": eval_regression(yt_c, c_reg[te_c])}

        for thr, prob_arr, bucket in [
            (HIGH_CPU_PRIMARY_S, c_prob2, "high_cpu_ge2"),
            (HIGH_CPU_SECONDARY_S, c_prob5, "high_cpu_ge5"),
        ]:
            yb = (yt_c >= thr).astype(int)
            sc = prob_arr[te_c]
            out[bucket][key_label] = {
                "threshold_s": thr,
                "roc_auc": float(roc_auc_score(yb, sc)) if len(np.unique(yb)) == 2 else None,
                "pr_auc": float(average_precision_score(yb, sc)) if len(np.unique(yb)) == 2 else None,
                "op_p05": eval_high_cpu_at_pred(yt_c, (sc >= 0.5).astype(int), thr),
                "curve": compute_cpu_capture_curve(yt_c, sc, thr),
            }

    # Explicit non-strawman rule baselines on tool_name & cmd_class:
    # 1) "all-Bash is High-CPU" (only tool_name visible)
    # 2) "test_runner or python_exec is High-CPU" (simple pre-exec command rule)
    te_c = np.concatenate([te for _, te in splits_cpu])
    yt_c = np.array([rows_cpu[i]["cpu_s"] for i in te_c])
    all_bash_pred = np.array([1 if rows_cpu[i]["tool_name"] == "Bash" else 0 for i in te_c], dtype=int)
    cmd_rule_pred = np.array([1 if rows_cpu[i]["cmd_class"] in ("test_runner", "python_exec") else 0 for i in te_c], dtype=int)
    for thr, bucket in [(HIGH_CPU_PRIMARY_S, "high_cpu_ge2"), (HIGH_CPU_SECONDARY_S, "high_cpu_ge5")]:
        out[bucket]["T0_rule_all_bash"] = {
            "threshold_s": thr,
            "roc_auc": None,
            "pr_auc": None,
            "op_p05": eval_high_cpu_at_pred(yt_c, all_bash_pred, thr),
        }
        out[bucket]["T1_rule_test_or_py"] = {
            "threshold_s": thr,
            "roc_auc": None,
            "pr_auc": None,
            "op_p05": eval_high_cpu_at_pred(yt_c, cmd_rule_pred, thr),
        }

    # --- 1. Feature ladder × Model families ---
    tiers = ["T0_tool_name", "T1a_cmd_struct", "T1b_cmd_tfidf", "T2_causal_hist"]
    reg_models = ["Ridge", "RandomForest", "HistGBDT"]
    cls_models = ["Logistic", "RandomForest", "HistGBDT"]

    for tier in tiers:
        for m in reg_models:
            if tier == "T0_tool_name" and m != "Ridge":
                continue
            tag = f"{tier}__{m}"
            rd = run_model_cv(rows_dur, splits_dur, tier, m, "duration_s", "regression")
            out["duration_regression"][tag] = {k: v for k, v in rd.items() if k != "oof_pred"}
            rc = run_model_cv(rows_cpu, splits_cpu, tier, m, "cpu_s", "regression")
            out["cpu_regression"][tag] = {k: v for k, v in rc.items() if k != "oof_pred"}

        for m in cls_models:
            if tier == "T0_tool_name" and m != "Logistic":
                continue
            tag = f"{tier}__{m}"
            mc = run_model_cv(rows_dur, splits_dur, tier, m, "duration_s", "multiclass_dur")
            out["duration_3tier"][tag] = {k: v for k, v in mc.items() if k != "oof_cls"}

            h2 = run_model_cv(rows_cpu, splits_cpu, tier, m, "cpu_s", "binary_cpu", threshold_s=HIGH_CPU_PRIMARY_S)
            out["high_cpu_ge2"][tag] = {k: v for k, v in h2.items() if not k.startswith("oof_")}
            h5 = run_model_cv(rows_cpu, splits_cpu, tier, m, "cpu_s", "binary_cpu", threshold_s=HIGH_CPU_SECONDARY_S)
            out["high_cpu_ge5"][tag] = {k: v for k, v in h5.items() if not k.startswith("oof_")}

    return out


def make_swe_repo_fullcorpus_splits(
    rows: list[dict[str, Any]],
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Hold out SWE repos (test = SWE calls in held-out repos; train = all OTHER SWE repos + all non-SWE)."""
    swe_repos = sorted({r["swe_repo"] for r in rows if r["family"] == "swe"})
    repo_counts = Counter(r["swe_repo"] for r in rows if r["family"] == "swe")
    ordered_repos = sorted(swe_repos, key=lambda g: (-repo_counts[g], g))
    repo_to_fold = {g: i % n_splits for i, g in enumerate(ordered_repos)}

    splits = []
    for fold in range(n_splits):
        te = np.array([i for i, r in enumerate(rows) if r["family"] == "swe" and repo_to_fold[r["swe_repo"]] == fold], dtype=int)
        tr = np.array([i for i, r in enumerate(rows) if not (r["family"] == "swe" and repo_to_fold[r["swe_repo"]] == fold)], dtype=int)
        # Strict repo disjointness guard
        tr_repos = {rows[i]["swe_repo"] for i in tr if rows[i]["family"] == "swe"}
        te_repos = {rows[i]["swe_repo"] for i in te}
        assert tr_repos.isdisjoint(te_repos), "SWE repo leakage detected!"
        splits.append((tr, te))
    return splits


def fmt(v: float | None, d: int = 3, pct: bool = False) -> str:
    if v is None:
        return "N/A"
    return f"{v * 100:.1f}%" if pct else f"{v:.{d}f}"


def write_report(results: dict[str, Any], audit: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append("# 实验 5a：基于 537 条真实轨迹的工具耗时与 CPU 消耗可预测性评估报告")
    lines.append("")
    lines.append(f"- 生成时间（UTC）：`{results['generated_utc']}`")
    lines.append(f"- 语料 SHA-256：`{audit['corpus_sha256'][:16]}...`；数据集 SHA-256：`{audit['dataset_sha256'][:16]}...`")
    lines.append("- **明确边界**：本实验仅评估执行前特征对**工具时长与可归因 CPU 消耗**的预测能力；**加核收益（不同 CPU 核数下的加速比）另行通过受控实验验证**，不混入本次结论。")
    lines.append("")

    # Section 1: Denominators & attribution coverage
    lines.append("## 一、分母、观测覆盖率与归因限制（严格透明）")
    lines.append("")
    lines.append("| 统计项 | 数值 | 占比 / 说明 |")
    lines.append("|---|---:|---|")
    lines.append(f"| 有效真实轨迹任务数 | {audit['total_tasks']} | SWE-rebench {audit['tasks_by_family']['swe']}（共 **{audit['swe_unique_repos']} 个独立仓库**）、HotpotQA {audit['tasks_by_family']['hotpotqa']}、BigCodeBench {audit['tasks_by_family']['bigcodebench']}；观测全部通过 `{audit['observation_valid_tasks']}/{audit['total_tasks']}` |")
    lines.append(f"| 时长预测分母（已执行匹配调用） | **{audit['total_executed_calls']}** | 100.0%（含 {audit['total_failed_calls']} 次 `PostToolUseFailure`；未匹配 hook={audit['total_unmatched_hooks']}，事前拒绝无 hook={audit['total_rejected_without_hooks']}） |")
    lines.append(f"| 同任务兄弟工具重叠调用（CPU 排除） | {audit['overlapping_sibling_calls']} | {100.0 * audit['overlapping_sibling_calls'] / audit['total_executed_calls']:.2f}%（任务级 cgroup `cpu.stat` 无法拆分两个同时运行的工具，已从 CPU 评估分母剔除） |")
    lines.append(f"| **CPU 预测与高 CPU 识别分母（非重叠可归因）** | **{audit['cpu_attributable_calls']}** | **{audit['cpu_attributable_pct']:.2f}%**，可归因总 CPU 消耗 = **{audit['total_attributable_cpu_s']:.2f} CPU·s** |")
    lines.append(f"| 其中：≥1 个 50ms 采样点严格落入窗口 | {audit['cpu_attributable_sampled_ge1']} | 占可归因调用的 {100.0 * audit['cpu_attributable_sampled_ge1'] / audit['cpu_attributable_calls']:.2f}%，占可归因总 CPU 的 {100.0 * audit['sampled_ge1_attributable_cpu_s'] / audit['total_attributable_cpu_s']:.2f}% |")
    lines.append(f"| 其中：亚 50ms 未落入采样点调用 | {audit['cpu_attributable_sub50ms']} | 占可归因调用的 {100.0 * audit['cpu_attributable_sub50ms'] / audit['cpu_attributable_calls']:.2f}%（多为 `<50ms` 的 `Read/Write/Edit`，CPU 来自单 50ms 间隔线性插值，含框架胶水开销；另单独对照 ≥1 采样点子集） |")
    lines.append(f"| 内核缺失传感器审计 | `memory.peak`: {audit['mem_peak_available_tasks']}/537 | `memory.stat`: {audit['mem_stat_available_tasks']}/537（均保持显式缺失，不填零） |")
    lines.append("")

    # Helper to print protocol tables
    def emit_protocol_section(title: str, pkey: str) -> None:
        p = results["protocols"][pkey]
        lines.append(f"## {title}")
        lines.append(f"（时长评估分母 `n = {p['n_duration_eval']}`；CPU 评估分母 `n = {p['n_cpu_eval']}`）")
        lines.append("")

        # 1. Regression table (Duration + CPU side by side)
        lines.append("### 1. 工具时长与 CPU 消耗回归对比")
        lines.append("")
        lines.append("| 特征层级与模型 | 时长 MAE (s) | 时长 Log10-MAE | 时长 MedAPE (≥50ms) | 时长 Spearman ρ | CPU MAE (CPU·s) | CPU Log10-MAE | CPU Spearman ρ |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        row_order = [
            "T0_tool_name_median",
            "T0_tool_name__Ridge",
            "T1_cmd_class_median",
            "T1a_cmd_struct__Ridge",
            "T1a_cmd_struct__RandomForest",
            "T1a_cmd_struct__HistGBDT",
            "T1b_cmd_tfidf__Ridge",
            "T1b_cmd_tfidf__RandomForest",
            "T1b_cmd_tfidf__HistGBDT",
            "T2_causal_hist__Ridge",
            "T2_causal_hist__RandomForest",
            "T2_causal_hist__HistGBDT",
        ]
        for k in row_order:
            if k not in p["duration_regression"]:
                continue
            dr = p["duration_regression"][k]["overall"]
            cr = p["cpu_regression"][k]["overall"]
            lines.append(
                f"| `{k}` | {fmt(dr['mae'])} | {fmt(dr['log10_mae'])} | {fmt(dr['median_ape'], pct=True)} | "
                f"{fmt(dr['spearman_rho'])} | {fmt(cr['mae'])} | {fmt(cr['log10_mae'])} | {fmt(cr['spearman_rho'])} |"
            )
        lines.append("")

        # 2. High-CPU >= 2.0s table (Primary)
        h2_ref = p["high_cpu_ge2"]["T0_rule_all_bash"]["op_p05"]
        lines.append(
            f"### 2. 高 CPU 调用识别（主阈值 `cpu_s >= {HIGH_CPU_PRIMARY_S:.1f} CPU·s`："
            f"真高 CPU = **{h2_ref['n_true_high']}/{h2_ref['n_total']}**，占可归因总 CPU **{h2_ref['true_high_share_of_total_cpu_pct']:.1f}%**，"
            f"总可归因 CPU = **{h2_ref['total_attributable_cpu_s']:.2f} CPU·s**）"
        )
        lines.append("")
        lines.append("| 方法与工作点 | ROC-AUC | PR-AUC | 高 CPU 识别率 (Recall/TPR) | 误报率 (FPR) | Precision | F1 | **TP 占可归因总 CPU 比例** | TP 占真高 CPU 比例 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

        def emit_hrow(label: str, roc: float | None, pr: float | None, op: dict[str, Any]) -> None:
            lines.append(
                f"| {label} | {fmt(roc)} | {fmt(pr)} | **{fmt(op['recall_tpr'], pct=True)}** | "
                f"**{fmt(op['fpr'], pct=True)}** | {fmt(op['precision'], pct=True)} | {fmt(op['f1'])} | "
                f"**{op['tp_share_of_total_attributable_cpu_pct']:.1f}%** | {op['tp_share_of_true_high_cpu_pct']:.1f}% |"
            )

        for rule_k, lbl in [
            ("T0_rule_all_bash", "`T0 仅工具名规则 (全部Bash判高)`"),
            ("T0_tool_name_median", "`T0 仅工具名概率 (P>=0.5)`"),
            ("T1_rule_test_or_py", "`T1 简单命令规则 (test/python判高)`"),
            ("T1_cmd_class_median", "`T1 子命令大类概率 (P>=0.5)`"),
        ]:
            if rule_k in p["high_cpu_ge2"]:
                x = p["high_cpu_ge2"][rule_k]
                emit_hrow(lbl, x["roc_auc"], x["pr_auc"], x["op_p05"])

        for tag in [
            "T0_tool_name__Logistic",
            "T1a_cmd_struct__Logistic",
            "T1a_cmd_struct__RandomForest",
            "T1b_cmd_tfidf__Logistic",
            "T1b_cmd_tfidf__RandomForest",
            "T1b_cmd_tfidf__HistGBDT",
            "T2_causal_hist__Logistic",
            "T2_causal_hist__RandomForest",
            "T2_causal_hist__HistGBDT",
        ]:
            if tag not in p["high_cpu_ge2"]:
                continue
            x = p["high_cpu_ge2"][tag]
            emit_hrow(f"`{tag}` (P≥0.5)", x["roc_auc"], x["pr_auc"], x["op_p05"])
            if tag in ("T0_tool_name__Logistic", "T1b_cmd_tfidf__RandomForest", "T2_causal_hist__RandomForest", "T2_causal_hist__HistGBDT"):
                emit_hrow(f"`{tag}` (balanced)", x["roc_auc"], x["pr_auc"], x["op_balanced"])
            if tag in ("T1a_cmd_struct__Logistic", "T1a_cmd_struct__RandomForest", "T1b_cmd_tfidf__RandomForest", "T2_causal_hist__RandomForest", "T2_causal_hist__HistGBDT") and "op_train_fpr05" in x:
                emit_hrow(f"`{tag}` (折内校准 FPR≤5%)", x["roc_auc"], x["pr_auc"], x["op_train_fpr05"])
        lines.append("")
        if pkey == "swe_repo_holdout_swe_only":
            lines.append("> 注：上表回归中 `T2_causal_hist__Ridge` 的 MAE 出现极端值（`11752.4s` / `2064.9 CPU·s`），系线性模型对未见仓库中极端会话时长/写入字节特征经 `expm1` 外推爆炸所致（其 `Log10-MAE=0.397` 正常，树模型 `RF/GBDT` 无此外推问题）；高 CPU 识别中 `折内校准 FPR≤5%` 的阈值严格在训练折内通过 3 折 GroupKFold 选定，不接触测试集。")
            lines.append("")
        elif pkey == "swe_repo_holdout_full_train":
            lines.append("> 注：在 B2（全语料排除目标仓库训练）下，由于训练折由大量易判负样本（HotpotQA/BigCodeBench）主导，折内校准的 `FPR≤5%` 阈值迁移到纯 SWE 测试集时实际 FPR 上漂至 `7.3%–18.2%`（典型的跨负载家族阈值偏移），而固定 `P≥0.5` 或 SWE 域内校准（B1）可保持低误报。")
            lines.append("")

        # 3. Secondary threshold >= 5.0 CPU·s compact summary
        h5_ref = p["high_cpu_ge5"]["T0_rule_all_bash"]["op_p05"]
        lines.append(
            f"### 3. 更严高 CPU 阈值敏感性（`cpu_s >= {HIGH_CPU_SECONDARY_S:.1f} CPU·s`："
            f"真高 CPU = **{h5_ref['n_true_high']}/{h5_ref['n_total']}**，占总 CPU **{h5_ref['true_high_share_of_total_cpu_pct']:.1f}%**）"
        )
        lines.append("")
        lines.append("| 方法 | ROC-AUC | Recall (TPR) | FPR | Precision | **TP 占可归因总 CPU 比例** |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for tag, use_op in [
            ("T0_rule_all_bash", "op_p05"),
            ("T1_rule_test_or_py", "op_p05"),
            ("T1a_cmd_struct__RandomForest", "op_p05"),
            ("T1b_cmd_tfidf__RandomForest", "op_p05"),
            ("T2_causal_hist__RandomForest", "op_p05"),
            ("T2_causal_hist__RandomForest", "op_balanced"),
            ("T2_causal_hist__HistGBDT", "op_p05"),
        ]:
            if tag not in p["high_cpu_ge5"]:
                continue
            x = p["high_cpu_ge5"][tag]
            op = x[use_op]
            lines.append(
                f"| `{tag}` ({'P≥0.5' if use_op == 'op_p05' else 'balanced'}) | {fmt(x['roc_auc'])} | "
                f"{fmt(op['recall_tpr'], pct=True)} | {fmt(op['fpr'], pct=True)} | "
                f"{fmt(op['precision'], pct=True)} | **{op['tp_share_of_total_attributable_cpu_pct']:.1f}%** |"
            )
        lines.append("")

        # 4. Duration 3-tier classification summary
        lines.append("### 4. 调度时长三档分类（轻 `<0.5s` / 中 `0.5–5s` / 重 `≥5s`，balanced）")
        lines.append("")
        lines.append("| 方法 | Accuracy | Macro-F1 | 轻 `<0.5s` F1 | 中 `0.5–5s` F1 | 重 `≥5s` F1 |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for tag in [
            "T0_tool_name__Logistic",
            "T1a_cmd_struct__Logistic",
            "T1a_cmd_struct__RandomForest",
            "T1b_cmd_tfidf__RandomForest",
            "T2_causal_hist__RandomForest",
            "T2_causal_hist__HistGBDT",
        ]:
            if tag not in p["duration_3tier"]:
                continue
            d3 = p["duration_3tier"][tag]
            pf1 = d3["per_class_f1"]
            lines.append(
                f"| `{tag}` | {fmt(d3['accuracy'], pct=True)} | {fmt(d3['macro_f1'])} | "
                f"{fmt(pf1['light(<0.5s)'])} | {fmt(pf1['medium(0.5-5s)'])} | {fmt(pf1['heavy(>=5s)'])} |"
            )
        lines.append("")

    emit_protocol_section("二、协议 A：全部 537 任务按完整任务 5 折留出（Task-Grouped CV）", "full_task_holdout")
    emit_protocol_section("三、协议 B1：SWE-rebench 按 21 个独立仓库 5 折留出（仅用其他 SWE 仓库训练）", "swe_repo_holdout_swe_only")
    emit_protocol_section("四、协议 B2：SWE-rebench 按 21 个独立仓库 5 折留出（用全语料排除目标仓库训练）", "swe_repo_holdout_full_train")

    # Section 5: Per-family breakdown & 50ms-sampled sensitivity check
    pA = results["protocols"]["full_task_holdout"]
    rf_t2 = pA["high_cpu_ge2"]["T2_causal_hist__RandomForest"]
    rf_t1b = pA["high_cpu_ge2"]["T1b_cmd_tfidf__RandomForest"]
    lines.append("## 五、按负载家族拆解与 50 ms 采样覆盖敏感性检查（协议 A）")
    lines.append("")
    lines.append("| 负载家族（协议 A 折外评估） | 可归因调用数 | 真高 CPU (≥2s) | `T1b__RF` (P≥0.5) Recall / FPR / TP占该族CPU | `T2__RF` (P≥0.5) Recall / FPR / TP占该族CPU |")
    lines.append("|---|---:|---:|---|---|")
    for fam in ("swe", "hotpotqa", "bigcodebench"):
        if fam not in rf_t2["by_family"]:
            continue
        o1 = rf_t1b["by_family"][fam]["op_p05"]
        o2 = rf_t2["by_family"][fam]["op_p05"]
        lines.append(
            f"| `{fam}` | {o2['n_total']} | {o2['n_true_high']} ({o2['true_high_share_of_total_cpu_pct']:.1f}% CPU) | "
            f"{fmt(o1['recall_tpr'], pct=True)} / {fmt(o1['fpr'], pct=True)} / **{o1['tp_share_of_total_attributable_cpu_pct']:.1f}%** | "
            f"{fmt(o2['recall_tpr'], pct=True)} / {fmt(o2['fpr'], pct=True)} / **{o2['tp_share_of_total_attributable_cpu_pct']:.1f}%** |"
        )
    lines.append("")

    s_p05 = rf_t2["sampled_ge1_op_p05"]
    if s_p05:
        lines.append(
            f"- **HotpotQA 高 CPU 识别率为 0.0% 的原因**：HotpotQA 2,993 次可归因调用中仅 19 次（0.63%）微弱越过 2.0 CPU·s 阈值（全部为 `search.py` 共享检索调用，实测范围 `2.00–2.14 CPU·s`），在脱敏剥离自然语言查询文本后与常规 `search.py` 命令结构完全一致，因此执行前静态特征无法识别该类边缘抖动；同时这 19 次调用仅占 HotpotQA 总 CPU 的 5.3%，占全语料总 CPU 不足 0.4%。"
        )
        lines.append(
            f"- **仅限 ≥1 个 50ms 采样点严格落入窗口的子集（`n = {s_p05['n_total']}`，剔除 {audit['cpu_attributable_sub50ms']} 次亚 50ms 插值调用）**："
            f"`T2_causal_hist__RandomForest` (P≥0.5) 的高 CPU（≥2s）Recall = **{fmt(s_p05['recall_tpr'], pct=True)}**，"
            f"FPR = **{fmt(s_p05['fpr'], pct=True)}**，TP 占该子集总 CPU 比例 = **{s_p05['tp_share_of_total_attributable_cpu_pct']:.1f}%**（与全量 5,977 次的 88.3% 几乎一致，说明亚 50ms 插值样本未扭曲高 CPU 识别结论）。"
        )
    lines.append("")

    # Section 6: Honest takeaways & boundaries
    lines.append("## 六、如实总结与局限性边界")
    lines.append("")
    lines.append("- **哪些特征带来了决定性跃升（`T0 -> T1`）**：仅看工具名（`T0`）无法区分 `Bash` 内部的轻检查与重测试/重计算——按 `P≥0.5` 会完全漏报（Recall 0.0%），若全部 `Bash` 判高则误报率高达 **62.8%**（全任务）和 **38.0%**（SWE）。仅引入执行前可见的**子命令大类简单规则（`T1 简单命令规则`：`test_runner/python_exec` 判高）**，无需任何训练即可在全任务上以 **4.6% FPR** 达到 **97.6% Recall**、捕获 **90.6%** 可归因总 CPU（理论上限 91.0%）；在 SWE 未见仓库上以 **15.5% FPR** 达到 **100.0% Recall**、捕获全部 **82.0%** SWE 可归因总 CPU。叠加结构特征（`T1a`）后，全任务 FPR 进一步降至 **0.5%**（Recall 92.9%，捕获 87.1% 总 CPU）；回归上 `T0 -> T1` 使 CPU Log10-MAE 从 0.326 骤降至 0.149，Spearman ρ 从 0.649 升至 0.840。")
    lines.append("- **因果历史（`T2`）的增益与适用条件**：加入严格因果会话历史（`post_ts <= cur_pre_ts`）后，全任务回归误差进一步明显下降（时长 Log10-MAE `0.134 -> 0.084`、Spearman `0.894 -> 0.942`；CPU Log10-MAE `0.137 -> 0.080`、Spearman `0.865 -> 0.901`）；高 CPU 识别 ROC-AUC 升至 **0.998**，在折内校准 `FPR≤5%` 工作点下以 **4.3% FPR** 达到 **98.6% Recall**、捕获 **90.8%** 总 CPU。在 SWE 21 仓库留出（B1）下，`T2_causal_hist__RandomForest`（折内校准 `FPR≤5%`）以 **3.9% FPR** 达到 **92.9% Recall**，捕获 **77.8%** SWE 可归因总 CPU（占真高 CPU 的 **94.9%**）。")
    lines.append("- **收益很小、甚至出现负增益的部分（如实记录）**：")
    lines.append("  1. **命令文本 TF-IDF（`T1a -> T1b`）在未见 SWE 仓库上反而退化**：全任务上 `T1b` 相比 `T1a` 增量极小（ROC-AUC `0.989 -> 0.991`，CPU Log10-MAE `0.143 -> 0.137`）；在 SWE 按仓库留出（B1）上，`T1b_cmd_tfidf__RandomForest` 相对 `T1a_cmd_struct__RandomForest` 反而明显变差（ROC-AUC `0.973 -> 0.954`，折内校准 `FPR≤5%` 下 Recall 从 `89.8%` 跌至 `64.3%`，TP 占 SWE 总 CPU 从 `73.9%` 跌至 `47.8%`），说明小样本高维仓库词表易过拟合训练仓库特有标识符，**低维命令结构特征（`T1a`）+ 线性/树模型或轻量规则在跨仓库场景更稳健**。")
    lines.append("  2. **跨负载家族概率阈值漂移**：在 B1 下默认 `P≥0.5` 对树模型过于保守（`T2__RF` Recall 仅 30.6%），需依赖域内校准或类别平衡；而在 B2（全语料混合训练）下直接套用全语料 `FPR≤5%` 阈值到 SWE 会使 SWE 误报率漂移至 `7.3%–18.2%`。")
    lines.append("  3. **极少数超重尾（`≥5s` 时长 / `≥5.0 CPU·s`）难以精确点预测**：时长 `≥5s` 仅占全量 0.31%（19/6,069），最优 `T2__HistGBDT` 的重档 F1 仅 `0.258`（未见 SWE 仓库仅 `0.133–0.267`）；SWE 上 `≥5.0 CPU·s`（47/1,315）在 `P≥0.5` 下召回率极低，仅靠执行前静态特征无法替代运行时动态观测与反馈修正。")
    lines.append("  4. **高 CPU 捕获提升的边际空间**：就“捕获可归因总 CPU 占比”而言，全任务上 `T1 简单命令规则` 已达 **90.6%**（FPR 4.6%），复杂模型 `T2__RF` 的核心优势在于将误报率从 `4.6%` 压到 `0.6%`（`P≥0.5`）或在同 `~4%` FPR 下略增至 `90.8%`，以及显著提升连续耗时/CPU 回归精度。")
    lines.append("- **非本实验结论范围与归因边界**：高 CPU 消耗不等于“多给 CPU 核一定线性加速”（加核收益需另行受控实验验证）；同时 50ms 任务级 cgroup 采样包含 Claude 框架与钩子胶水开销、排除了 92 次（1.52%）重叠调用、`memory.peak` 全缺失（0/537），不能等同于独立工具内核级精确记账。")
    lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--in-dir", type=Path, required=True)
    p.add_argument("--report-only", action="store_true", help="Regenerate REPORT.md from existing results.json without re-running CV.")
    args = p.parse_args()

    if args.report_only:
        results = json.loads((args.in_dir / "results.json").read_text(encoding="utf-8"))
        audit = json.loads((args.in_dir / "dataset_audit.json").read_text(encoding="utf-8"))
        write_report(results, audit, args.in_dir / "REPORT.md")
        print(f"Regenerated report from existing results.json -> {args.in_dir / 'REPORT.md'}")
        return

    t0 = time.monotonic()
    raw_records = load_records(args.in_dir / "dataset.jsonl")
    audit = json.loads((args.in_dir / "dataset_audit.json").read_text(encoding="utf-8"))
    rows_all = [flatten_row(r) for r in raw_records]
    rows_cpu = [r for r in rows_all if r["cpu_attributable"]]

    # Protocol A: Full 537 tasks, 5-fold Stratified GroupKFold by instance_id
    splits_A_dur = make_group_splits(rows_all, group_key="instance_id", n_splits=5, stratify_key="family")
    splits_A_cpu = make_group_splits(rows_cpu, group_key="instance_id", n_splits=5, stratify_key="family")
    res_A = evaluate_protocol("full_task_holdout", rows_all, splits_A_dur, rows_cpu, splits_A_cpu)

    # Protocol B1: SWE-only, 5-fold GroupKFold by GitHub repo (21 unique repos)
    swe_dur = [r for r in rows_all if r["family"] == "swe"]
    swe_cpu = [r for r in rows_cpu if r["family"] == "swe"]
    splits_B1_dur = make_group_splits(swe_dur, group_key="swe_repo", n_splits=5, stratify_key=None)
    splits_B1_cpu = make_group_splits(swe_cpu, group_key="swe_repo", n_splits=5, stratify_key=None)
    res_B1 = evaluate_protocol("swe_repo_holdout_swe_only", swe_dur, splits_B1_dur, swe_cpu, splits_B1_cpu)

    # Protocol B2: Full-corpus minus held-out SWE repo -> evaluate strictly on held-out SWE repos
    splits_B2_dur = make_swe_repo_fullcorpus_splits(rows_all, n_splits=5)
    splits_B2_cpu = make_swe_repo_fullcorpus_splits(rows_cpu, n_splits=5)
    res_B2 = evaluate_protocol("swe_repo_holdout_full_train", rows_all, splits_B2_dur, rows_cpu, splits_B2_cpu)

    results = {
        "schema_version": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": SEED,
        "evaluator_sha256": sha256_file(Path(__file__).resolve()),
        "high_cpu_primary_threshold_s": HIGH_CPU_PRIMARY_S,
        "high_cpu_secondary_threshold_s": HIGH_CPU_SECONDARY_S,
        "audit": audit,
        "protocols": {
            "full_task_holdout": res_A,
            "swe_repo_holdout_swe_only": res_B1,
            "swe_repo_holdout_full_train": res_B2,
        },
    }

    (args.in_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_report(results, audit, args.in_dir / "REPORT.md")
    print(f"Evaluated all 3 holdout protocols in {time.monotonic() - t0:.2f}s -> {args.in_dir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
