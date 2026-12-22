#!/usr/bin/env python3
"""
Leak-free F427X PA nanopore multiplexed consensus & hierarchical audit pipeline
(ACS Omega revision replacement for multiplex-blending-ensemble-acs-omega-published-version.py).

Fixes ALL FIVE bugs found in the published script:
  1. Loader bug: record-scoped accumulator eliminates N(N+1)/2 file duplication.
     Also aligns feature column ordering to the first loaded PKL's canonical key list.
  2. Oracle test-time routing leak: removes `aromatic_test` routing completely.
     (No ground-truth class mask is ever applied to OOF or test events.)
  3. In-sample stacking leak: replaces in-sample Stage 1 / Stage 2 probabilities
     with strictly inner stratified K-fold out-of-fold (OOF) predictions inside X_train.
  4. Cross-pore unpaired pooling bug: stops running pore A's classifier on pore B's events.
     Instead, evaluates true *in silico* parallel multi-read consensus across held-out
     single-pore test sets under equal read budgets (e.g., WT+WT vs. F427A+F427A vs.
     WT+F427A; WTx3 vs. F427Ax3 vs. WT+F427A+F427Y).
  5. Explicit `multi:softprob` objective, deterministic per-pore seeding, and non-overwriting
     output filenames (editable SVG + 4-decimal TXT/CSV reports).

Outputs saved to:
    ./results/
        - multiplex_consensus_summary_15ms.txt
        - consensus_benchmarks_15ms.csv
        - consensus_scaling_15ms.csv
        - consensus_per_peptide_f1_15ms.csv
        - consensus_all_seeds_15ms.csv
        - hierarchical_leakfree_audit_15ms.csv   (when RUN_HIERARCHICAL_AUDIT = True)
    ./plots/
        - multiplex_cm_norm_WT_F427A_2read_15ms.svg
        - multiplex_cm_counts_WT_F427A_2read_15ms.svg
        - multiplex_cm_norm_WT_F427A_F427Y_3read_15ms.svg
        - multiplex_cm_counts_WT_F427A_F427Y_3read_15ms.svg
        - multiplex_per_peptide_f1_comparison_15ms.svg
        - multiplex_consensus_scaling_15ms.svg
"""

import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # Headless rendering to avoid GUI backend crashes
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
import xgboost as xgb

# Editable vector fonts for publication graphics
mpl.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 11

# Custom database classes live in parent directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
COMMON_PARENT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))
if COMMON_PARENT_DIR not in sys.path:
    sys.path.insert(0, COMMON_PARENT_DIR)

try:
    from database.PeptideEventsDatabase import (
        PeptideEventsDatabase,
        PeptideTranslocationEvents,
        ProcessedPeptideData,
    )
    from database.PeptideDatabase import PeptideData, PeptideDatabase
    print("Successfully imported database classes.")
except ImportError as e:
    print(f"Error importing database classes: {e}")
    print(f"Current sys.path: {sys.path}")
    sys.exit(1)


# ---------------------------------------------------------------------------
# User Configuration
# ---------------------------------------------------------------------------
NANOPORE_LIST = ['PA', 'PA_F427A', 'PA_F427Y']
DISPLAY_NAMES = {'PA': 'WT', 'PA_F427A': 'F427A', 'PA_F427Y': 'F427Y'}
SEEDS = [42, 32, 22, 12, 2]
MIN_EVENT_DURATION_MS = 15
TEST_SIZE = 0.2
DOWNSAMPLE_TO_MIN_EVENTS = True

# Inner OOF settings (fit strictly inside X_train — ZERO test leakage)
OOF_FOLDS = 3
OOF_N_ESTIMATORS = 500      # Raise to 1000 for identical depth to full fit (~2x slower)
LAPLACE_ALPHA = 0.5         # Smoothing for OOF confusion-matrix emission probabilities

# Monte Carlo parallel multi-read consensus evaluation (held-out test sets only)
N_TRIALS_PER_CLASS = 2000   # 14,000 simulated analyte reads per combo per seed
PRIMARY_FUSION_RULE = 'Cal-Prob-Bayes'  # Choices: 'Cal-Prob-Bayes', 'Soft-Vote', 'CM-Bayes'

# Audit single-pore hierarchical architecture with ZERO oracle & OOF stacking
RUN_HIERARCHICAL_AUDIT = True
HIER_S1_ESTIMATORS = 400
HIER_S2_ESTIMATORS = 400
HIER_META_ESTIMATORS = 300


# ---------------------------------------------------------------------------
# 1. Deduplicated Data Loader (loads raw pool ONCE per nanopore)
# ---------------------------------------------------------------------------
def load_raw_pool_from_database(
    peptide_names_list: list[str],
    peptide_labels_encoding: dict[str, int],
    desired_processing_params: dict,
    raw_db_query: dict | None = None,
    processed_events_output_dir: str = './processed_data',
) -> tuple[dict[int, list[np.ndarray]], list[str], dict]:
    """
    Loads all deduplicated event-level feature vectors from the database ONCE
    for a given nanopore query using a record-scoped accumulator so each raw
    recording contributes exactly once (eliminating N(N+1)/2 duplication).
    """
    database_dir = os.path.join(COMMON_PARENT_DIR, 'database')
    raw_db_json_path = os.path.join(database_dir, 'peptide_data.json')
    processed_events_db_json_path = os.path.join(database_dir, 'peptide_events_data.json')

    print(f"Attempting to load raw database from: {raw_db_json_path}")
    print(f"Attempting to load processed events database from: {processed_events_db_json_path}")

    raw_db = PeptideDatabase(db_file=raw_db_json_path)
    processed_events_db = PeptideEventsDatabase(db_file=processed_events_db_json_path)

    events_by_label: dict[int, list[np.ndarray]] = {
        peptide_labels_encoding[p]: [] for p in peptide_names_list
    }
    raw_record_counts: dict[str, int] = {}
    loaded_record_counts: dict[str, int] = {}
    raw_event_counts: dict[str, int] = {}

    master_event_level_feature_keys: list[str] = []
    master_feature_set: set[str] = set()
    params_string = json.dumps(desired_processing_params, sort_keys=True)
    param_hash = hashlib.sha256(params_string.encode('utf-8')).hexdigest()[:16]

    print("--- Starting Deduplicated Data Loading/Processing from Databases ---")

    for peptide_name in peptide_names_list:
        print(f"\nSearching for data for Peptide: {peptide_name}")
        encoded_label = peptide_labels_encoding[peptide_name]
        loaded_for_peptide = 0

        effective_raw_query = {'peptide_name': peptide_name}
        if raw_db_query:
            effective_raw_query.update(raw_db_query)

        raw_records = raw_db.retrieve_records(query=effective_raw_query)
        raw_record_counts[peptide_name] = len(raw_records) if raw_records else 0

        if not raw_records:
            print(f"  No raw records found for '{peptide_name}'. Skipping.")
            loaded_record_counts[peptide_name] = 0
            raw_event_counts[peptide_name] = 0
            continue

        print(f"  Found {len(raw_records)} raw records for '{peptide_name}'.")

        for raw_record in raw_records:
            sanitized_peptide_name = "".join(
                c if c.isalnum() else '_' for c in raw_record.peptide_name
            ).replace('__', '_').strip('_')
            expected_processed_filename = f"{sanitized_peptide_name}_{raw_record._id[:8]}_{param_hash}.pkl"

            existing_processed_records = processed_events_db.retrieve_processed_records(
                query={'raw_record_id': raw_record._id, 'processed_file': expected_processed_filename}
            )

            if existing_processed_records:
                selected_processed_record = existing_processed_records[0]
            else:
                print(f"    Processing new stream: {raw_record.data_file} (ID: {raw_record._id[:8]})")
                event_processor_for_new = PeptideTranslocationEvents(raw_record, desired_processing_params)
                newly_processed_record = event_processor_for_new.process_stream(
                    output_dir=processed_events_output_dir
                )
                if newly_processed_record:
                    processed_events_db.add_processed_record(newly_processed_record)
                    selected_processed_record = newly_processed_record
                else:
                    print(f"    Failed to process raw record {raw_record._id}. Skipping.")
                    continue

            pkl_filepath = processed_events_db.get_processed_file_path(selected_processed_record._id)
            event_processor_for_load = PeptideTranslocationEvents(
                raw_record, selected_processed_record.processing_params
            )

            if not event_processor_for_load.load_events(pkl_filepath):
                print(f"    Failed to load events from {os.path.basename(pkl_filepath)}")
                continue

            events_data_from_pkl = event_processor_for_load.get_events_data()
            feature_names_from_pkl = event_processor_for_load.get_feature_names()

            if not (events_data_from_pkl and feature_names_from_pkl):
                print(f"    PKL file {os.path.basename(pkl_filepath)} missing events or feature names. Skipping.")
                continue

            current_keys: list[str] = []
            current_keys.extend(feature_names_from_pkl.get('event_level_scalar', []))
            current_keys.extend(feature_names_from_pkl.get('event_level_vector_flat', []))
            current_keys.extend(feature_names_from_pkl.get('event_level_matrix_flat', []))

            if not master_event_level_feature_keys:
                master_event_level_feature_keys = list(current_keys)
                master_feature_set = set(master_event_level_feature_keys)
            else:
                if set(current_keys) != master_feature_set:
                    raise ValueError(
                        f"Inconsistent feature names in {os.path.basename(pkl_filepath)}. "
                        f"Expected: {master_feature_set}, Found: {set(current_keys)}"
                    )
                if current_keys != master_event_level_feature_keys:
                    print(f"    Note: Reordering features in {os.path.basename(pkl_filepath)} to canonical order.")

            # Record-scoped list (guarantees exact single append per raw record)
            current_record_features: list[np.ndarray] = []
            for event_dict in events_data_from_pkl:
                event_features_list = []
                for key in master_event_level_feature_keys:
                    if key in event_dict:
                        val = event_dict[key]
                        if isinstance(val, (list, np.ndarray)):
                            event_features_list.extend(np.asarray(val).flatten().tolist())
                        else:
                            event_features_list.append(val)
                    else:
                        event_features_list.append(np.nan)
                current_record_features.append(np.array(event_features_list, dtype=np.float32))

            if not current_record_features:
                continue

            events_by_label[encoded_label].extend(current_record_features)
            loaded_for_peptide += 1

        loaded_record_counts[peptide_name] = loaded_for_peptide
        raw_event_counts[peptide_name] = len(events_by_label[encoded_label])
        print(f"  Total deduplicated events for {peptide_name}: {raw_event_counts[peptide_name]} ({loaded_for_peptide} files)")

    total_raw_events = sum(raw_event_counts.values())
    print(f"--- Finished Loading: {total_raw_events} total deduplicated events, {len(master_event_level_feature_keys)} features ---")

    metadata = {
        'raw_record_counts': raw_record_counts,
        'loaded_record_counts': loaded_record_counts,
        'raw_event_counts': raw_event_counts,
        'total_raw_events': total_raw_events,
    }
    return events_by_label, master_event_level_feature_keys, metadata


def sample_balanced_dataset(
    events_by_label: dict[int, list[np.ndarray]],
    peptide_names_list: list[str],
    peptide_labels_encoding: dict[str, int],
    random_state: int,
    downsample_to_min_events: bool = True,
) -> tuple[np.ndarray, np.ndarray, str, int]:
    """Deterministic class-balancing matching the single-stage benchmark script."""
    counts = {p: len(events_by_label[peptide_labels_encoding[p]]) for p in peptide_names_list}
    active = [p for p in peptide_names_list if counts[p] > 0]
    if not active:
        return np.array([]), np.array([]), 'N/A', 0

    min_peptide = min(active, key=lambda p: counts[p])
    min_events = counts[min_peptide]

    features_out: list[np.ndarray] = []
    labels_out: list[int] = []

    if downsample_to_min_events and min_events > 0:
        random.seed(random_state)
        for p in peptide_names_list:
            lbl = peptide_labels_encoding[p]
            pool = events_by_label[lbl]
            chosen = random.sample(pool, min_events) if len(pool) > min_events else list(pool)
            features_out.extend(chosen)
            labels_out.extend([lbl] * len(chosen))
    else:
        for p in peptide_names_list:
            lbl = peptide_labels_encoding[p]
            pool = events_by_label[lbl]
            features_out.extend(pool)
            labels_out.extend([lbl] * len(pool))

    return np.array(features_out, dtype=np.float32), np.array(labels_out, dtype=np.int32), min_peptide, min_events


# ---------------------------------------------------------------------------
# 2. Calibration & Emission Matrix Helpers (fit strictly on OOF inside X_train)
# ---------------------------------------------------------------------------
def clip_and_log(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    return np.log(p)


def fit_temperature(oof_probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fits scalar temperature T > 0 minimizing multiclass NLL on OOF log-probs."""
    logits = clip_and_log(oof_probs)

    def nll(T: float) -> float:
        scaled = softmax(logits / T, axis=1)
        idx = np.arange(len(y_true))
        return float(-np.mean(np.log(np.clip(scaled[idx, y_true], 1e-15, 1.0))))

    res = minimize_scalar(nll, bounds=(0.25, 10.0), method='bounded')
    return float(res.x) if res.success else 1.0


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    return softmax(clip_and_log(probs) / T, axis=1)


def compute_smoothed_emission_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    alpha: float = 0.5,
) -> np.ndarray:
    """Row-normalized P(pred | true) with Laplace smoothing alpha."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes))).astype(np.float64)
    return (cm + alpha) / (cm.sum(axis=1, keepdims=True) + alpha * num_classes)


# ---------------------------------------------------------------------------
# 3. Leak-Free Single-Pore Hierarchical (Stage 1 -> Stage 2 -> Meta) Audit
# ---------------------------------------------------------------------------
def run_single_pore_leakfree_hierarchical(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    aromatic_ids: list[int],
    non_aromatic_ids: list[int],
    num_classes: int,
    seed: int,
    n_splits: int = 3,
) -> dict:
    """
    Strictly leak-free single-pore Stage 1 -> Stage 2 -> Meta architecture:
      - Stage 1 binary aromatic vs. non-aromatic probabilities generated via
        inner stratified K-fold OOF inside X_train.
      - Stage 2 specialists receive raw features + OOF Stage 1 probability.
      - At OOF and test time, BOTH Stage 2 specialists score EVERY event
        unconditionally (ZERO ground-truth `aromatic_test` oracle routing).
      - Predicted Stage 1 probability soft-weights Stage 2 vectors before the
        meta-classifier (XGBoost, max_depth=3).
    """
    y_train_arom = np.isin(y_train, aromatic_ids).astype(np.int32)
    arom_g2l = {g: l for l, g in enumerate(aromatic_ids)}
    non_g2l = {g: l for l, g in enumerate(non_aromatic_ids)}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def make_s1(rs: int):
        return xgb.XGBClassifier(
            objective='binary:logistic',
            n_estimators=HIER_S1_ESTIMATORS,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0,
            reg_lambda=1,
            random_state=rs,
            n_jobs=-1,
            eval_metric='logloss',
        )

    def make_s2(n_cls: int, rs: int):
        return xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=n_cls,
            n_estimators=HIER_S2_ESTIMATORS,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0,
            reg_lambda=1,
            random_state=rs,
            n_jobs=-1,
            eval_metric='mlogloss',
        )

    s1_oof = np.zeros(len(X_train), dtype=np.float64)
    for f_idx, (tr_i, va_i) in enumerate(skf.split(X_train, y_train)):
        m1 = make_s1(seed + 100 + f_idx)
        m1.fit(X_train[tr_i], y_train_arom[tr_i])
        s1_oof[va_i] = m1.predict_proba(X_train[va_i])[:, 1]

    s1_full = make_s1(seed)
    s1_full.fit(X_train, y_train_arom)
    s1_test = s1_full.predict_proba(X_test)[:, 1]

    X_train_aug = np.hstack([X_train, s1_oof[:, None].astype(np.float32)])
    X_test_aug = np.hstack([X_test, s1_test[:, None].astype(np.float32)])

    s2_arom_oof = np.zeros((len(X_train), len(aromatic_ids)), dtype=np.float64)
    s2_non_oof = np.zeros((len(X_train), len(non_aromatic_ids)), dtype=np.float64)

    for f_idx, (tr_i, va_i) in enumerate(skf.split(X_train_aug, y_train)):
        tr_arom_mask = np.isin(y_train[tr_i], aromatic_ids)
        tr_non_mask = np.isin(y_train[tr_i], non_aromatic_ids)

        m2_a = make_s2(len(aromatic_ids), seed + 200 + f_idx)
        m2_a.fit(
            X_train_aug[tr_i][tr_arom_mask],
            np.array([arom_g2l[g] for g in y_train[tr_i][tr_arom_mask]], dtype=np.int32),
        )
        s2_arom_oof[va_i] = m2_a.predict_proba(X_train_aug[va_i])

        m2_n = make_s2(len(non_aromatic_ids), seed + 300 + f_idx)
        m2_n.fit(
            X_train_aug[tr_i][tr_non_mask],
            np.array([non_g2l[g] for g in y_train[tr_i][tr_non_mask]], dtype=np.int32),
        )
        s2_non_oof[va_i] = m2_n.predict_proba(X_train_aug[va_i])

    tr_arom_all = np.isin(y_train, aromatic_ids)
    tr_non_all = np.isin(y_train, non_aromatic_ids)

    m2_a_full = make_s2(len(aromatic_ids), seed + 1)
    m2_a_full.fit(
        X_train_aug[tr_arom_all],
        np.array([arom_g2l[g] for g in y_train[tr_arom_all]], dtype=np.int32),
    )
    s2_arom_test = m2_a_full.predict_proba(X_test_aug)

    m2_n_full = make_s2(len(non_aromatic_ids), seed + 2)
    m2_n_full.fit(
        X_train_aug[tr_non_all],
        np.array([non_g2l[g] for g in y_train[tr_non_all]], dtype=np.int32),
    )
    s2_non_test = m2_n_full.predict_proba(X_test_aug)

    def build_meta_X(p_arom: np.ndarray, p_a: np.ndarray, p_n: np.ndarray) -> np.ndarray:
        full_p = np.zeros((len(p_arom), num_classes), dtype=np.float32)
        for l_idx, g_idx in enumerate(aromatic_ids):
            full_p[:, g_idx] = p_arom * p_a[:, l_idx]
        for l_idx, g_idx in enumerate(non_aromatic_ids):
            full_p[:, g_idx] = (1.0 - p_arom) * p_n[:, l_idx]
        return np.hstack([p_arom[:, None].astype(np.float32), full_p])

    X_meta_train = build_meta_X(s1_oof, s2_arom_oof, s2_non_oof)
    X_meta_test = build_meta_X(s1_test, s2_arom_test, s2_non_test)

    soft_routed_pred = np.argmax(X_meta_test[:, 1:], axis=1)

    meta_clf = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=num_classes,
        n_estimators=HIER_META_ESTIMATORS,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=-1,
        eval_metric='mlogloss',
    )
    meta_clf.fit(X_meta_train, y_train)
    meta_pred = meta_clf.predict(X_meta_test)

    return {
        'stage1_acc': float(accuracy_score(np.isin(y_test, aromatic_ids).astype(int), (s1_test >= 0.5).astype(int))),
        'soft_routed_acc': float(accuracy_score(y_test, soft_routed_pred)),
        'soft_routed_f1': float(f1_score(y_test, soft_routed_pred, average='macro', zero_division=0)),
        'meta_acc': float(accuracy_score(y_test, meta_pred)),
        'meta_f1': float(f1_score(y_test, meta_pred, average='macro', zero_division=0)),
    }


# ---------------------------------------------------------------------------
# 4. Monte Carlo Parallel Multi-Read Consensus Evaluation (Strictly Held-Out)
# ---------------------------------------------------------------------------
def evaluate_consensus_combo(
    pore_sequence: list[str],
    test_cache_for_seed: dict[str, dict],
    num_classes: int,
    n_trials_per_class: int,
    rng: np.random.Generator,
    fusion_rule: str = 'Cal-Prob-Bayes',
) -> dict:
    """
    Simulates `n_trials_per_class` independent analytes per peptide class being
    interrogated by `pore_sequence` (e.g., ['PA', 'PA_F427A']). All reads are
    drawn strictly from held-out test splits; within any single trial, duplicate
    pores draw DISTINCT test events without replacement whenever possible.
    """
    pore_counts: dict[str, int] = {}
    for p in pore_sequence:
        pore_counts[p] = pore_counts.get(p, 0) + 1

    per_trial_replace = {
        p: cnt > min(len(idxs) for idxs in test_cache_for_seed[p]['class_indices'])
        for p, cnt in pore_counts.items()
    }

    y_true_all = np.repeat(np.arange(num_classes, dtype=np.int32), n_trials_per_class)
    score_accum = np.zeros((num_classes * n_trials_per_class, num_classes), dtype=np.float64)

    for c in range(num_classes):
        sl = slice(c * n_trials_per_class, (c + 1) * n_trials_per_class)
        for p, cnt in pore_counts.items():
            cache = test_cache_for_seed[p]
            cls_idxs = cache['class_indices'][c]
            n_avail = len(cls_idxs)
            if not per_trial_replace[p]:
                if cnt == 1:
                    drawn = rng.integers(0, n_avail, size=(n_trials_per_class, 1))
                else:
                    rand_keys = rng.random((n_trials_per_class, n_avail))
                    drawn = np.argpartition(rand_keys, cnt - 1, axis=1)[:, :cnt]
            else:
                drawn = rng.integers(0, n_avail, size=(n_trials_per_class, cnt))

            sel = cls_idxs[drawn]

            if fusion_rule == 'Cal-Prob-Bayes':
                score_accum[sl] += cache['test_cal_log_probs'][sel].sum(axis=1)
            elif fusion_rule == 'Soft-Vote':
                score_accum[sl] += cache['test_cal_probs'][sel].sum(axis=1)
            elif fusion_rule == 'CM-Bayes':
                preds = cache['test_preds'][sel]
                em_log = cache['oof_em_log']
                for k_col in range(cnt):
                    score_accum[sl] += em_log[:, preds[:, k_col]].T
            else:
                raise ValueError(f"Unknown fusion rule: {fusion_rule}")

    y_pred_all = np.argmax(score_accum, axis=1).astype(np.int32)
    cm = confusion_matrix(y_true_all, y_pred_all, labels=list(range(num_classes)))
    acc = float(accuracy_score(y_true_all, y_pred_all))
    macro_f1 = float(f1_score(y_true_all, y_pred_all, average='macro', zero_division=0))
    per_cls_f1 = f1_score(y_true_all, y_pred_all, labels=list(range(num_classes)), average=None, zero_division=0)
    per_cls_rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

    a_a, a_t = int(cm[0, 0]), int(cm[0, 3])
    t_a, t_t = int(cm[3, 0]), int(cm[3, 3])
    tot_2x2 = a_a + a_t + t_a + t_t
    at_bin_acc = float((a_a + t_t) / tot_2x2) if tot_2x2 > 0 else np.nan

    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'min_class_f1': float(np.min(per_cls_f1)),
        'min_class_recall': float(np.min(per_cls_rec)),
        'per_class_f1': per_cls_f1,
        'per_class_recall': per_cls_rec,
        'ala_thr_2x2_acc': at_bin_acc,
        'cm': cm,
    }


def compute_exact_single_read_metrics(cache: dict, num_classes: int) -> dict:
    """Exact held-out test metrics (no MC sampling noise) for M=1 single-pore baselines."""
    y_t = cache['y_test']
    y_p = cache['test_preds']
    cm = confusion_matrix(y_t, y_p, labels=list(range(num_classes)))
    acc = float(accuracy_score(y_t, y_p))
    macro_f1 = float(f1_score(y_t, y_p, average='macro', zero_division=0))
    per_cls_f1 = f1_score(y_t, y_p, labels=list(range(num_classes)), average=None, zero_division=0)
    per_cls_rec = np.diag(cm) / np.maximum(cm.sum(axis=1), 1)

    a_a, a_t = int(cm[0, 0]), int(cm[0, 3])
    t_a, t_t = int(cm[3, 0]), int(cm[3, 3])
    tot_2x2 = a_a + a_t + t_a + t_t
    at_bin_acc = float((a_a + t_t) / tot_2x2) if tot_2x2 > 0 else np.nan

    return {
        'accuracy': acc,
        'macro_f1': macro_f1,
        'min_class_f1': float(np.min(per_cls_f1)),
        'min_class_recall': float(np.min(per_cls_rec)),
        'per_class_f1': per_cls_f1,
        'per_class_recall': per_cls_rec,
        'ala_thr_2x2_acc': at_bin_acc,
        'cm': cm,
    }


# ---------------------------------------------------------------------------
# 5. Plotting Helpers (editable SVG, manuscript styling, zero legend overlap)
# ---------------------------------------------------------------------------
def plot_confusion_matrix_svg(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    filename: str,
    normalized: bool = False,
) -> None:
    if normalized:
        row_sums = cm.sum(axis=1, keepdims=True)
        plot_data = np.divide(cm.astype(float), row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)
        fmt = ".2f"
        vmin, vmax = 0.0, 1.0
    else:
        plot_data = cm
        fmt = "d"
        vmin, vmax = 0, int(cm.max()) if cm.size else 1

    fig, ax = plt.subplots(figsize=(6.4, 5.8))
    sns.heatmap(
        plot_data,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        cbar=False,
        vmin=vmin,
        vmax=vmax,
        linewidths=0.8,
        linecolor='black',
        square=True,
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={"size": 12},
        ax=ax,
    )
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(1.0)

    threshold = vmin + 0.55 * (vmax - vmin)
    for text_obj in ax.texts:
        try:
            val = float(text_obj.get_text())
            text_obj.set_color('white' if val > threshold else 'black')
        except ValueError:
            pass

    ax.set_xlabel('Predicted Peptide', fontsize=13, labelpad=8)
    ax.set_ylabel('True Peptide', fontsize=13, labelpad=8)
    ax.set_title(title, fontsize=12.5, fontweight='bold', pad=10)
    ax.tick_params(axis='x', labelsize=11, rotation=0)
    ax.tick_params(axis='y', labelsize=11, rotation=0)

    plt.tight_layout()
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, format='svg', bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_per_peptide_comparison_svg(
    f1_df: pd.DataFrame,
    combos_to_plot: list[tuple[str, str]],
    peptide_labels: list[str],
    title: str,
    filename: str,
) -> None:
    palette = ['#1f1f1f', '#d62728', '#7f7f7f', '#ff9896', '#2ca02c', '#1f77b4']
    x = np.arange(len(peptide_labels))
    n_bars = len(combos_to_plot)
    w = 0.82 / n_bars

    fig, ax = plt.subplots(figsize=(9.4, 5.1))
    for i, (combo_key, legend_label) in enumerate(combos_to_plot):
        sub = f1_df[f1_df['Combo'] == combo_key].set_index('Peptide_Short').reindex(peptide_labels)
        if sub['F1_Mean'].isna().all():
            continue
        offset = (i - (n_bars - 1) / 2.0) * w
        ax.bar(
            x + offset,
            sub['F1_Mean'].values.astype(float),
            width=w,
            color=palette[i % len(palette)],
            edgecolor='black',
            linewidth=0.45,
            yerr=sub['F1_SD'].values.astype(float),
            capsize=2.0,
            error_kw={'elinewidth': 0.8, 'ecolor': '#222222'},
            label=legend_label,
            zorder=3,
        )

    ax.axhline(1.0 / len(peptide_labels), color='gray', linestyle='--', linewidth=1.0, zorder=2, label='Chance (0.143)')
    ax.set_xticks(x)
    ax.set_xticklabels(peptide_labels, fontsize=11)
    ax.set_xlabel('Guest-host peptide', fontsize=12, labelpad=6)
    ax.set_ylabel('F1-score (Mean ± SD)', fontsize=12, labelpad=6)
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis='y', linestyle=':', linewidth=0.6, alpha=0.6, zorder=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color('black')
        spine.set_linewidth(0.9)
    # Place legend cleanly below axes so no bar is ever occluded
    ax.legend(
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),
        frameon=True,
        facecolor='white',
        edgecolor='black',
        fontsize=9.0,
        ncol=4,
    )
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)

    plt.tight_layout()
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, format='svg', bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_scaling_curve_svg(
    scaling_df: pd.DataFrame,
    title: str,
    filename: str,
) -> None:
    series_style = {
        'WT (homo)':         ('#1f1f1f', '--', 'o'),
        'F427A (homo)':      ('#d62728', '--', 's'),
        'F427Y (homo)':      ('#1f77b4', '--', '^'),
        'WT+F427A (alt.)':   ('#2ca02c', '-',  'D'),
        'WT+F427A+F427Y':    ('#9467bd', '-',  'P'),
    }

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.7), sharex=True)
    metrics = [('Acc_Mean', 'Acc_SD', 'Overall Accuracy'), ('MinF1_Mean', 'MinF1_SD', 'Worst-Class (Min) F1-score')]

    for ax, (m_col, s_col, ylabel) in zip(axes, metrics):
        for series_name, (color, ls, marker) in series_style.items():
            sub = scaling_df[scaling_df['Series'] == series_name].sort_values('Reads_M')
            if sub.empty:
                continue
            ax.errorbar(
                sub['Reads_M'].values,
                sub[m_col].values,
                yerr=sub[s_col].values,
                color=color,
                linestyle=ls,
                marker=marker,
                markersize=6.5,
                linewidth=1.9,
                capsize=3,
                label=series_name,
            )
        ax.set_xlabel('Number of independent reads (M)', fontsize=11.5)
        ax.set_ylabel(ylabel, fontsize=11.5)
        ax.set_xticks([1, 2, 3, 4, 6])
        ax.set_ylim(0.30, 1.02)
        ax.grid(True, linestyle=':', linewidth=0.6, alpha=0.6)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_color('black')
            spine.set_linewidth(0.9)

    axes[0].set_title('Overall Consensus Accuracy', fontsize=12, fontweight='bold')
    axes[1].set_title('Weakest-Peptide F1 Floor', fontsize=12, fontweight='bold')
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.05), ncol=5, frameon=True, facecolor='white', edgecolor='black', fontsize=9.2)
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.02)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    plt.savefig(filename, format='svg', bbox_inches='tight', transparent=True)
    plt.close(fig)


def format_cm_text(cm: np.ndarray, class_names: list[str], normalized: bool = False) -> str:
    col_w = 8
    header = f"{'True/Pred':<11}" + "".join(f"{name:>{col_w}}" for name in class_names)
    if not normalized:
        header += f"{'Total':>{col_w}}"
    sep = "-" * len(header)
    lines = [header, sep]
    for i, name in enumerate(class_names):
        row = cm[i]
        rsum = int(row.sum())
        if normalized:
            vals = [(v / rsum if rsum > 0 else 0.0) for v in row]
            lines.append(f"{name:<11}" + "".join(f"{v:>{col_w}.4f}" for v in vals))
        else:
            lines.append(f"{name:<11}" + "".join(f"{int(v):>{col_w}d}" for v in row) + f"{rsum:>{col_w}d}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Main Execution
# ---------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()

    processed_dir = os.path.join(SCRIPT_DIR, 'processed_data')
    plots_dir = os.path.join(SCRIPT_DIR, 'plots')
    results_dir = os.path.join(SCRIPT_DIR, 'results')
    for d in (processed_dir, plots_dir, results_dir):
        os.makedirs(d, exist_ok=True)

    peptide_labels_encoding = {
        'guesthost_Ala': 0,
        'guesthost_Leu': 1,
        'guesthost_Phe': 2,
        'guesthost_Thr': 3,
        'guesthost_Trp': 4,
        'guesthost_TrpDL': 5,
        'guesthost_Tyr': 6,
    }
    ordered_peptides = list(peptide_labels_encoding.keys())
    peptide_short = ['Ala', 'Leu', 'Phe', 'Thr', 'Trp', 'TrpDL', 'Tyr']
    num_classes = len(ordered_peptides)

    aromatic_ids = [peptide_labels_encoding[p] for p in ['guesthost_Phe', 'guesthost_Trp', 'guesthost_TrpDL', 'guesthost_Tyr']]
    non_aromatic_ids = [peptide_labels_encoding[p] for p in ['guesthost_Ala', 'guesthost_Leu', 'guesthost_Thr']]

    desired_processing_params = {
        'high_pass_cutoff_frequency': 0,
        'filter_order': 3,
        'polynomial_degree': 2,
        'apply_polynomial_correction': True,
        'sampling_rate_hz': 400,
        'min_event_duration_ms': MIN_EVENT_DURATION_MS,
        'low_pass_filter_type': 'none',
        'low_pass_filter_params': {
            'bessel': {'cutoff_hz': 250, 'order': 4},
            'median': {'window_size': 3},
        },
    }

    base_xgb_params = {
        'objective': 'multi:softprob',
        'num_class': num_classes,
        'n_estimators': 1000,
        'learning_rate': 0.05,
        'max_depth': 5,
        'min_child_weight': 1,
        'gamma': 0,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'n_jobs': -1,
        'eval_metric': 'mlogloss',
    }

    print("=" * 92)
    print(f"LEAK-FREE F427X MULTIPLEX CONSENSUS & HIERARCHICAL AUDIT ({MIN_EVENT_DURATION_MS} ms, N={len(SEEDS)})")
    print(f"Primary fusion rule: {PRIMARY_FUSION_RULE} | Trials/class/seed: {N_TRIALS_PER_CLASS}")
    print("=" * 92)

    raw_pools: dict[str, dict[int, list[np.ndarray]]] = {}
    pool_meta: dict[str, dict] = {}
    for pore in NANOPORE_LIST:
        print(f"\n### LOADING PORE: {DISPLAY_NAMES[pore]} ({pore}) ###")
        raw_db_query = {
            'experimental': True,
            'nanopore_name': pore,
            'voltage': 70,
            'time_sampling': 400,
            'peptide_conc': {'$gte': 5, '$lte': 20},
        }
        pool, _, meta = load_raw_pool_from_database(
            peptide_names_list=ordered_peptides,
            peptide_labels_encoding=peptide_labels_encoding,
            desired_processing_params=desired_processing_params,
            raw_db_query=raw_db_query,
            processed_events_output_dir=processed_dir,
        )
        if meta['total_raw_events'] == 0 or any(meta['raw_event_counts'][p] == 0 for p in ordered_peptides):
            print(f"ERROR: Incomplete data for {pore}. Exiting.")
            sys.exit(1)
        raw_pools[pore] = pool
        pool_meta[pore] = meta

    test_caches: dict[int, dict[str, dict]] = {}
    calibration_rows: list[dict] = []
    hierarchical_rows: list[dict] = []
    ddof = 1 if len(SEEDS) > 1 else 0

    for seed in SEEDS:
        print(f"\n{'#' * 88}")
        print(f"# SEED {seed}: TRAINING BASE MODELS, OOF CALIBRATION, & HIERARCHICAL AUDIT")
        print(f"{'#' * 88}")
        test_caches[seed] = {}

        for pore in NANOPORE_LIST:
            dname = DISPLAY_NAMES[pore]
            X, y, min_pep, min_ev = sample_balanced_dataset(
                raw_pools[pore], ordered_peptides, peptide_labels_encoding,
                random_state=seed, downsample_to_min_events=DOWNSAMPLE_TO_MIN_EVENTS,
            )
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=TEST_SIZE, random_state=seed, stratify=y
            )

            skf = StratifiedKFold(n_splits=OOF_FOLDS, shuffle=True, random_state=seed)
            oof_probs = np.zeros((len(X_train), num_classes), dtype=np.float64)
            oof_params = dict(base_xgb_params)
            oof_params['n_estimators'] = OOF_N_ESTIMATORS

            for f_idx, (tr_i, va_i) in enumerate(skf.split(X_train, y_train)):
                clf_oof = xgb.XGBClassifier(**oof_params, random_state=seed + 10 + f_idx)
                clf_oof.fit(X_train[tr_i], y_train[tr_i])
                oof_probs[va_i] = clf_oof.predict_proba(X_train[va_i])

            temp_T = fit_temperature(oof_probs, y_train)
            oof_preds = np.argmax(oof_probs, axis=1).astype(np.int32)
            oof_em = compute_smoothed_emission_matrix(y_train, oof_preds, num_classes, alpha=LAPLACE_ALPHA)

            clf = xgb.XGBClassifier(**base_xgb_params, random_state=seed)
            clf.fit(X_train, y_train)
            test_probs = clf.predict_proba(X_test).astype(np.float64)
            test_preds = np.argmax(test_probs, axis=1).astype(np.int32)
            test_cal_probs = apply_temperature(test_probs, temp_T)
            test_cal_log_probs = clip_and_log(test_cal_probs)

            raw_nll = float(log_loss(y_test, np.clip(test_probs, 1e-12, 1.0), labels=list(range(num_classes))))
            cal_nll = float(log_loss(y_test, np.clip(test_cal_probs, 1e-12, 1.0), labels=list(range(num_classes))))
            base_acc = float(accuracy_score(y_test, test_preds))
            base_f1 = float(f1_score(y_test, test_preds, average='macro', zero_division=0))

            print(
                f"  [{dname:<5}] Acc={base_acc:.4f} | MacroF1={base_f1:.4f} | "
                f"OOF T={temp_T:.3f} | Test NLL: {raw_nll:.4f} -> {cal_nll:.4f} (cal)"
            )

            calibration_rows.append({
                'Nanopore': pore,
                'Display_Name': dname,
                'Seed': seed,
                'Min_Events_Per_Class': min_ev,
                'Bottleneck': min_pep,
                'SingleStage_Acc': round(base_acc, 4),
                'SingleStage_MacroF1': round(base_f1, 4),
                'OOF_Temp_T': round(temp_T, 4),
                'Test_NLL_Raw': round(raw_nll, 4),
                'Test_NLL_Cal': round(cal_nll, 4),
            })

            test_caches[seed][pore] = {
                'y_test': y_test,
                'test_preds': test_preds,
                'test_probs': test_probs,
                'test_cal_probs': test_cal_probs,
                'test_cal_log_probs': test_cal_log_probs,
                'oof_em_log': np.log(np.clip(oof_em, 1e-12, 1.0)),
                'class_indices': [np.where(y_test == c)[0] for c in range(num_classes)],
                'temp_T': temp_T,
            }

            if RUN_HIERARCHICAL_AUDIT:
                h_res = run_single_pore_leakfree_hierarchical(
                    X_train, y_train, X_test, y_test,
                    aromatic_ids, non_aromatic_ids, num_classes,
                    seed=seed, n_splits=OOF_FOLDS,
                )
                print(
                    f"          Hierarchical (leak-free): S1_Arom_Acc={h_res['stage1_acc']:.4f} | "
                    f"SoftRouted_Acc={h_res['soft_routed_acc']:.4f} | Meta_Acc={h_res['meta_acc']:.4f}"
                )
                hierarchical_rows.append({
                    'Nanopore': pore,
                    'Display_Name': dname,
                    'Seed': seed,
                    'SingleStage_Acc': round(base_acc, 4),
                    'SingleStage_F1': round(base_f1, 4),
                    'Stage1_Arom_Acc': round(h_res['stage1_acc'], 4),
                    'SoftRouted_Acc': round(h_res['soft_routed_acc'], 4),
                    'SoftRouted_F1': round(h_res['soft_routed_f1'], 4),
                    'LeakFree_Meta_Acc': round(h_res['meta_acc'], 4),
                    'LeakFree_Meta_F1': round(h_res['meta_f1'], 4),
                    'Delta_Meta_vs_Single': round(h_res['meta_acc'] - base_acc, 4),
                })

    benchmark_combos = [
        ('WT',                 ['PA'],                             1, 'WT (homo)'),
        ('F427A',              ['PA_F427A'],                       1, 'F427A (homo)'),
        ('F427Y',              ['PA_F427Y'],                       1, 'F427Y (homo)'),
        ('WT+WT',              ['PA', 'PA'],                       2, 'WT (homo)'),
        ('F427A+F427A',        ['PA_F427A', 'PA_F427A'],           2, 'F427A (homo)'),
        ('F427Y+F427Y',        ['PA_F427Y', 'PA_F427Y'],           2, 'F427Y (homo)'),
        ('WT+F427A',           ['PA', 'PA_F427A'],                 2, 'WT+F427A (alt.)'),
        ('WT+F427Y',           ['PA', 'PA_F427Y'],                 2, None),
        ('F427A+F427Y',        ['PA_F427A', 'PA_F427Y'],           2, None),
        ('WTx3',               ['PA', 'PA', 'PA'],                 3, 'WT (homo)'),
        ('F427Ax3',            ['PA_F427A', 'PA_F427A', 'PA_F427A'], 3, 'F427A (homo)'),
        ('F427Yx3',            ['PA_F427Y', 'PA_F427Y', 'PA_F427Y'], 3, 'F427Y (homo)'),
        ('WT+F427A+F427Y',     ['PA', 'PA_F427A', 'PA_F427Y'],     3, 'WT+F427A+F427Y'),
        ('WT+WT+F427A',        ['PA', 'PA', 'PA_F427A'],           3, None),
        ('WT+F427A+F427A',     ['PA', 'PA_F427A', 'PA_F427A'],     3, None),
        ('WTx4',               ['PA'] * 4,                         4, 'WT (homo)'),
        ('F427Ax4',            ['PA_F427A'] * 4,                   4, 'F427A (homo)'),
        ('F427Yx4',            ['PA_F427Y'] * 4,                   4, 'F427Y (homo)'),
        ('(WT+F427A)x2',       ['PA', 'PA_F427A'] * 2,             4, 'WT+F427A (alt.)'),
        ('WTx6',               ['PA'] * 6,                         6, 'WT (homo)'),
        ('F427Ax6',            ['PA_F427A'] * 6,                   6, 'F427A (homo)'),
        ('F427Yx6',            ['PA_F427Y'] * 6,                   6, 'F427Y (homo)'),
        ('(WT+F427A)x3',       ['PA', 'PA_F427A'] * 3,             6, 'WT+F427A (alt.)'),
        ('(WT+F427A+F427Y)x2', ['PA', 'PA_F427A', 'PA_F427Y'] * 2, 6, 'WT+F427A+F427Y'),
    ]

    fusion_rules = ['Cal-Prob-Bayes', 'Soft-Vote', 'CM-Bayes']

    print(f"\n{'=' * 92}")
    print(f"RUNNING PARALLEL MULTI-READ CONSENSUS ({N_TRIALS_PER_CLASS} trials/class x {len(SEEDS)} seeds)")
    print(f"{'=' * 92}")

    all_seed_rows: list[dict] = []
    primary_results: dict[str, list[dict]] = {name: [] for name, _, _, _ in benchmark_combos}

    for combo_name, pore_seq, reads_m, series_name in benchmark_combos:
        rules_to_eval = ['Exact'] if reads_m == 1 else fusion_rules
        for rule in rules_to_eval:
            for seed in SEEDS:
                if reads_m == 1:
                    res = compute_exact_single_read_metrics(test_caches[seed][pore_seq[0]], num_classes)
                else:
                    h_seed = int(hashlib.md5(f"{combo_name}|{rule}|{seed}".encode()).hexdigest()[:8], 16)
                    rng = np.random.default_rng(h_seed)
                    res = evaluate_consensus_combo(
                        pore_seq, test_caches[seed], num_classes,
                        N_TRIALS_PER_CLASS, rng, fusion_rule=rule,
                    )

                row = {
                    'Combo': combo_name,
                    'Reads_M': reads_m,
                    'Series': series_name or '',
                    'Fusion_Rule': rule,
                    'Seed': seed,
                    'Accuracy': round(res['accuracy'], 4),
                    'Macro_F1': round(res['macro_f1'], 4),
                    'Min_Class_F1': round(res['min_class_f1'], 4),
                    'Min_Class_Recall': round(res['min_class_recall'], 4),
                    'AlaThr_2x2_Acc': round(res['ala_thr_2x2_acc'], 4),
                }
                for c_i, p_lbl in enumerate(peptide_short):
                    row[f'F1_{p_lbl}'] = round(float(res['per_class_f1'][c_i]), 4)
                all_seed_rows.append(row)

                if reads_m == 1 or rule == PRIMARY_FUSION_RULE:
                    primary_results[combo_name].append({
                        'seed': seed,
                        'accuracy': res['accuracy'],
                        'macro_f1': res['macro_f1'],
                        'min_class_f1': res['min_class_f1'],
                        'min_class_recall': res['min_class_recall'],
                        'per_class_f1': res['per_class_f1'],
                        'ala_thr_2x2_acc': res['ala_thr_2x2_acc'],
                        'cm': res['cm'],
                    })

        pr_list = primary_results[combo_name]
        accs = np.array([r['accuracy'] for r in pr_list])
        minf = np.array([r['min_class_f1'] for r in pr_list])
        at2 = np.array([r['ala_thr_2x2_acc'] for r in pr_list])
        print(
            f"  {combo_name:<20} (M={reads_m}) | Acc={accs.mean():.4f} ± {accs.std(ddof=ddof):.4f} | "
            f"MinF1={minf.mean():.4f} | AlaThr2x2={at2.mean():.4f}"
        )

    all_seeds_df = pd.DataFrame(all_seed_rows)
    all_seeds_df.to_csv(os.path.join(results_dir, f'consensus_all_seeds_{MIN_EVENT_DURATION_MS}ms.csv'), index=False)

    bench_rows, f1_long_rows, scaling_rows = [], [], []
    for combo_name, _, reads_m, series_name in benchmark_combos:
        rules_present = ['Exact'] if reads_m == 1 else fusion_rules
        for rule in rules_present:
            sub = all_seeds_df[(all_seeds_df['Combo'] == combo_name) & (all_seeds_df['Fusion_Rule'] == rule)]
            b_row = {
                'Combo': combo_name,
                'Reads_M': reads_m,
                'Fusion_Rule': rule,
                'Acc_Mean': round(float(sub['Accuracy'].mean()), 4),
                'Acc_SD': round(float(sub['Accuracy'].std(ddof=ddof)), 4),
                'MacroF1_Mean': round(float(sub['Macro_F1'].mean()), 4),
                'MacroF1_SD': round(float(sub['Macro_F1'].std(ddof=ddof)), 4),
                'MinF1_Mean': round(float(sub['Min_Class_F1'].mean()), 4),
                'MinF1_SD': round(float(sub['Min_Class_F1'].std(ddof=ddof)), 4),
                'AlaThr2x2_Mean': round(float(sub['AlaThr_2x2_Acc'].mean()), 4),
                'AlaThr2x2_SD': round(float(sub['AlaThr_2x2_Acc'].std(ddof=ddof)), 4),
            }
            for p_lbl in peptide_short:
                b_row[f'MeanF1_{p_lbl}'] = round(float(sub[f'F1_{p_lbl}'].mean()), 4)
                b_row[f'SDF1_{p_lbl}'] = round(float(sub[f'F1_{p_lbl}'].std(ddof=ddof)), 4)
            bench_rows.append(b_row)

            if (reads_m == 1 or rule == PRIMARY_FUSION_RULE) and series_name:
                scaling_rows.append({
                    'Series': series_name,
                    'Combo': combo_name,
                    'Reads_M': reads_m,
                    'Acc_Mean': b_row['Acc_Mean'],
                    'Acc_SD': b_row['Acc_SD'],
                    'MacroF1_Mean': b_row['MacroF1_Mean'],
                    'MacroF1_SD': b_row['MacroF1_SD'],
                    'MinF1_Mean': b_row['MinF1_Mean'],
                    'MinF1_SD': b_row['MinF1_SD'],
                })
            if reads_m == 1 or rule == PRIMARY_FUSION_RULE:
                for p_lbl in peptide_short:
                    f1_long_rows.append({
                        'Combo': combo_name,
                        'Reads_M': reads_m,
                        'Peptide_Short': p_lbl,
                        'F1_Mean': b_row[f'MeanF1_{p_lbl}'],
                        'F1_SD': b_row[f'SDF1_{p_lbl}'],
                    })

    bench_df = pd.DataFrame(bench_rows)
    f1_long_df = pd.DataFrame(f1_long_rows)
    scaling_df = pd.DataFrame(scaling_rows)
    cal_df = pd.DataFrame(calibration_rows)

    bench_df.to_csv(os.path.join(results_dir, f'consensus_benchmarks_{MIN_EVENT_DURATION_MS}ms.csv'), index=False)
    f1_long_df.to_csv(os.path.join(results_dir, f'consensus_per_peptide_f1_{MIN_EVENT_DURATION_MS}ms.csv'), index=False)
    scaling_df.to_csv(os.path.join(results_dir, f'consensus_scaling_{MIN_EVENT_DURATION_MS}ms.csv'), index=False)

    if RUN_HIERARCHICAL_AUDIT and hierarchical_rows:
        hier_df = pd.DataFrame(hierarchical_rows)
        hier_df.to_csv(os.path.join(results_dir, f'hierarchical_leakfree_audit_{MIN_EVENT_DURATION_MS}ms.csv'), index=False)
    else:
        hier_df = pd.DataFrame()

    for combo_key, tag, disp in [
        ('WT+F427A',       'WT_F427A_2read',       'WT + F427A (2 reads)'),
        ('WT+F427A+F427Y', 'WT_F427A_F427Y_3read', 'WT + F427A + F427Y (3 reads)'),
    ]:
        best_r = max(primary_results[combo_key], key=lambda r: (r['accuracy'], r['macro_f1']))
        plot_confusion_matrix_svg(
            best_r['cm'], peptide_short,
            title=f"{disp} — {PRIMARY_FUSION_RULE} (Seed {best_r['seed']}, Acc={best_r['accuracy']:.4f})",
            filename=os.path.join(plots_dir, f'multiplex_cm_norm_{tag}_{MIN_EVENT_DURATION_MS}ms.svg'),
            normalized=True,
        )
        plot_confusion_matrix_svg(
            best_r['cm'], peptide_short,
            title=f"{disp} Counts (Seed {best_r['seed']}, N={int(best_r['cm'].sum())})",
            filename=os.path.join(plots_dir, f'multiplex_cm_counts_{tag}_{MIN_EVENT_DURATION_MS}ms.svg'),
            normalized=False,
        )

    plot_per_peptide_comparison_svg(
        f1_long_df,
        combos_to_plot=[
            ('WT', 'WT (1 read)'),
            ('F427A', 'F427A (1 read)'),
            ('WT+WT', 'WT+WT (2 reads)'),
            ('F427A+F427A', 'F427A+F427A (2 reads)'),
            ('WT+F427A', 'WT+F427A (2 reads)'),
            ('WT+F427A+F427Y', 'WT+F427A+F427Y (3 reads)'),
        ],
        peptide_labels=peptide_short,
        title=f'Orthogonal Multi-Read Consensus ({PRIMARY_FUSION_RULE}, {MIN_EVENT_DURATION_MS} ms, N={len(SEEDS)})',
        filename=os.path.join(plots_dir, f'multiplex_per_peptide_f1_comparison_{MIN_EVENT_DURATION_MS}ms.svg'),
    )

    plot_scaling_curve_svg(
        scaling_df,
        title=f'Consensus Scaling vs. Read Budget ({PRIMARY_FUSION_RULE}, {MIN_EVENT_DURATION_MS} ms, N={len(SEEDS)})',
        filename=os.path.join(plots_dir, f'multiplex_consensus_scaling_{MIN_EVENT_DURATION_MS}ms.svg'),
    )

    elapsed = time.time() - t0
    txt_lines: list[str] = []
    txt_lines.append("=" * 100)
    txt_lines.append(f"LEAK-FREE F427X MULTIPLEX CONSENSUS & HIERARCHICAL AUDIT SUMMARY ({MIN_EVENT_DURATION_MS} ms, N={len(SEEDS)})")
    txt_lines.append("=" * 100)
    txt_lines.append(f"Generated:            {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    txt_lines.append(f"Total runtime:        {elapsed:.2f} s")
    txt_lines.append(f"Seeds:                {SEEDS}")
    txt_lines.append(f"Primary fusion rule:  {PRIMARY_FUSION_RULE}")
    txt_lines.append(f"OOF calibration:      {OOF_FOLDS}-fold inside X_train ({OOF_N_ESTIMATORS} trees), Laplace alpha={LAPLACE_ALPHA}")
    txt_lines.append(f"MC trials/class/seed: {N_TRIALS_PER_CLASS} ({N_TRIALS_PER_CLASS * num_classes} total/seed)")
    txt_lines.append("")

    txt_lines.append("-" * 100)
    txt_lines.append("1. DEDUPLICATED POOL & OOF TEMPERATURE CALIBRATION SUMMARY")
    txt_lines.append("-" * 100)
    txt_lines.append(f"{'Pore':<8} {'RawEvents':>10} {'Bal/Cls':>8} {'Bottleneck':<16} {'MeanAcc±SD':>17} {'MeanT':>8} {'NLL_Raw':>9} {'NLL_Cal':>9}")
    txt_lines.append("-" * 100)
    for pore in NANOPORE_LIST:
        sub = cal_df[cal_df['Nanopore'] == pore]
        acc_s = f"{sub['SingleStage_Acc'].mean():.4f} ± {sub['SingleStage_Acc'].std(ddof=ddof):.4f}"
        txt_lines.append(
            f"{DISPLAY_NAMES[pore]:<8} {pool_meta[pore]['total_raw_events']:>10d} "
            f"{int(sub['Min_Events_Per_Class'].iloc[0]):>8d} {sub['Bottleneck'].iloc[0]:<16} "
            f"{acc_s:>17} {sub['OOF_Temp_T'].mean():>8.3f} "
            f"{sub['Test_NLL_Raw'].mean():>9.4f} {sub['Test_NLL_Cal'].mean():>9.4f}"
        )
    txt_lines.append("")

    txt_lines.append("-" * 100)
    txt_lines.append(f"2. EQUAL-BUDGET CONSENSUS TABLE ({PRIMARY_FUSION_RULE} | MEAN ± SD ACROSS N={len(SEEDS)} SEEDS)")
    txt_lines.append("-" * 100)
    txt_lines.append(
        f"{'Combo':<20} {'M':>2} {'Acc (Mean±SD)':<18} {'F1 (Mean±SD)':<18} "
        f"{'MinF1':>7} {'AlaThr2x2':>10} {'Ala':>6} {'Thr':>6} {'Leu':>6} {'Phe':>6} {'Trp':>6} {'TrpDL':>6} {'Tyr':>6}"
    )
    txt_lines.append("-" * 100)
    for combo_name, _, reads_m, _ in benchmark_combos:
        if reads_m > 3:
            continue
        r_tag = 'Exact' if reads_m == 1 else PRIMARY_FUSION_RULE
        row = bench_df[(bench_df['Combo'] == combo_name) & (bench_df['Fusion_Rule'] == r_tag)].iloc[0]
        acc_s = f"{row['Acc_Mean']:.4f} ± {row['Acc_SD']:.4f}"
        f1_s = f"{row['MacroF1_Mean']:.4f} ± {row['MacroF1_SD']:.4f}"
        txt_lines.append(
            f"{combo_name:<20} {reads_m:>2d} {acc_s:<18} {f1_s:<18} "
            f"{row['MinF1_Mean']:>7.4f} {row['AlaThr2x2_Mean']:>10.4f} "
            f"{row['MeanF1_Ala']:>6.2f} {row['MeanF1_Thr']:>6.2f} {row['MeanF1_Leu']:>6.2f} "
            f"{row['MeanF1_Phe']:>6.2f} {row['MeanF1_Trp']:>6.2f} {row['MeanF1_TrpDL']:>6.2f} {row['MeanF1_Tyr']:>6.2f}"
        )
    txt_lines.append("")

    txt_lines.append("-" * 100)
    txt_lines.append("3. FUSION RULE SENSITIVITY CHECK (MEAN ACCURACY / MIN-CLASS F1)")
    txt_lines.append("-" * 100)
    txt_lines.append(f"{'Combo':<20} {'Cal-Prob-Bayes':>22} {'Soft-Vote':>22} {'CM-Bayes':>22}")
    txt_lines.append("-" * 100)
    for combo_name in ['WT+WT', 'F427A+F427A', 'WT+F427A', 'WTx3', 'F427Ax3', 'WT+F427A+F427Y', 'WT+F427A+F427A']:
        parts = []
        for rule in fusion_rules:
            r = bench_df[(bench_df['Combo'] == combo_name) & (bench_df['Fusion_Rule'] == rule)].iloc[0]
            parts.append(f"{r['Acc_Mean']:.4f} / {r['MinF1_Mean']:.4f}")
        txt_lines.append(f"{combo_name:<20} {parts[0]:>22} {parts[1]:>22} {parts[2]:>22}")
    txt_lines.append("")

    txt_lines.append("-" * 100)
    txt_lines.append(f"4. READ-BUDGET SCALING ({PRIMARY_FUSION_RULE}, M = 1 TO 6 INDEPENDENT READS)")
    txt_lines.append("-" * 100)
    txt_lines.append(f"{'Series':<18} {'M':>3} {'Acc (Mean±SD)':>20} {'MacroF1 (Mean±SD)':>20} {'MinF1 (Mean±SD)':>20}")
    txt_lines.append("-" * 100)
    for _, r in scaling_df.sort_values(['Series', 'Reads_M']).iterrows():
        txt_lines.append(
            f"{r['Series']:<18} {int(r['Reads_M']):>3d} "
            f"{r['Acc_Mean']:.4f} ± {r['Acc_SD']:.4f}     "
            f"{r['MacroF1_Mean']:.4f} ± {r['MacroF1_SD']:.4f}     "
            f"{r['MinF1_Mean']:.4f} ± {r['MinF1_SD']:.4f}"
        )
    txt_lines.append("")

    if not hier_df.empty:
        txt_lines.append("-" * 100)
        txt_lines.append("5. LEAK-FREE SINGLE-PORE HIERARCHICAL AUDIT (NO ORACLE ROUTING, 3-FOLD OOF STACKING)")
        txt_lines.append("-" * 100)
        txt_lines.append(
            f"{'Pore':<8} {'SingleStage Acc':>18} {'S1 Arom Acc':>13} {'SoftRouted Acc':>18} "
            f"{'Meta Acc':>18} {'Delta(Meta-1S)':>16}"
        )
        txt_lines.append("-" * 100)
        for pore in NANOPORE_LIST:
            s = hier_df[hier_df['Nanopore'] == pore]
            ss = f"{s['SingleStage_Acc'].mean():.4f} ± {s['SingleStage_Acc'].std(ddof=ddof):.4f}"
            sr = f"{s['SoftRouted_Acc'].mean():.4f} ± {s['SoftRouted_Acc'].std(ddof=ddof):.4f}"
            mt = f"{s['LeakFree_Meta_Acc'].mean():.4f} ± {s['LeakFree_Meta_Acc'].std(ddof=ddof):.4f}"
            dl = f"{s['Delta_Meta_vs_Single'].mean():+.4f} ± {s['Delta_Meta_vs_Single'].std(ddof=ddof):.4f}"
            txt_lines.append(
                f"{DISPLAY_NAMES[pore]:<8} {ss:>18} {s['Stage1_Arom_Acc'].mean():>13.4f} "
                f"{sr:>18} {mt:>18} {dl:>16}"
            )
        txt_lines.append("")

    for combo_key, label in [('WT+F427A', 'WT + F427A (2 reads)'), ('WT+F427A+F427Y', 'WT + F427A + F427Y (3 reads)')]:
        best_r = max(primary_results[combo_key], key=lambda r: (r['accuracy'], r['macro_f1']))
        txt_lines.append("-" * 100)
        txt_lines.append(f"6. BEST-SEED NORMALIZED CONFUSION MATRIX — {label} ({PRIMARY_FUSION_RULE}, Seed {best_r['seed']}, Acc={best_r['accuracy']:.4f})")
        txt_lines.append("-" * 100)
        txt_lines.append(format_cm_text(best_r['cm'], peptide_short, normalized=True))
        txt_lines.append("")

    summary_path = os.path.join(results_dir, f'multiplex_consensus_summary_{MIN_EVENT_DURATION_MS}ms.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(txt_lines))

    print(f"\n{'=' * 92}")
    print(f"COMPLETE in {elapsed:.2f} s — Summary saved to {summary_path}")
    print(f"{'=' * 92}")


if __name__ == '__main__':
    main()
