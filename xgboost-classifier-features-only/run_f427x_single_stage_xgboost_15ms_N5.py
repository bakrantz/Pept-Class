#!/usr/bin/env python3
"""
Single-execution benchmark pipeline for F427X PA nanopore single-stage XGBoost (F)
classification (ACS Omega re-analysis on deduplicated datasets).

Runs sequentially across:
    nanopore_list      = ['PA', 'PA_F427A', 'PA_F427Y']
    seeds              = [42, 32, 22, 12, 2]
    min_event_duration = 15 ms

Outputs saved to:
    ./plots/
        - xgboost_{pore}_cm_norm_best_seed{seed}_15ms.svg
        - xgboost_{pore}_cm_counts_best_seed{seed}_15ms.svg
        - figure3_per_peptide_f1_best_15ms.svg
        - figure3_per_peptide_f1_mean_sd_15ms.svg
    ./results/
        - xgboost_{pore}_summary_15ms.txt         (4-decimal metrics, best CM, Ala/Thr 2x2, feature gain)
        - all_nanopores_summary_15ms.txt          (combined Table S1 + Figure 3 + Ala/Thr summary)
        - table_s1_summary_15ms.csv               (overall accuracy, macro F1, per-class F1: best & mean±SD)
        - figure3_per_peptide_f1_summary_15ms.csv (tidy long table for plotting / downstream scripts)
        - table_event_counts_15ms.csv             (raw record counts, raw event counts, downsampled counts)
        - all_seeds_metrics_15ms.csv              (per-seed audit table across all 15 runs)
"""

import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime

import matplotlib
matplotlib.use('Agg')  # Forces headless rendering to prevent GUI backend crashes
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, fisher_exact
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
import xgboost as xgb

# Ensure editable vector fonts in exported SVGs matching manuscript typography
mpl.rcParams['svg.fonttype'] = 'none'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['font.size'] = 11

# Custom classes are required to access and process data in databases
# Assuming the database directory is in the parent of the directory holding this script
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
    for a given nanopore query, returning the un-downsampled pool grouped by
    encoded peptide label, the canonical ordered feature name list, and load
    metadata (raw file counts and event counts per peptide).

    Uses a record-local accumulator (`current_record_features`) so each raw
    recording is appended to the peptide pool exactly once, preventing the
    N(N+1)/2 duplication bug. Also aligns column ordering to the first loaded
    PKL's feature list if any subsequent PKL orders identical keys differently.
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
    raw_record_details: dict[str, list[tuple[str, str, int]]] = {}

    master_event_level_feature_keys: list[str] = []
    master_feature_set: set[str] = set()
    params_string = json.dumps(desired_processing_params, sort_keys=True)
    param_hash = hashlib.sha256(params_string.encode('utf-8')).hexdigest()[:16]

    print("--- Starting Deduplicated Data Loading/Processing from Databases ---")

    for peptide_name in peptide_names_list:
        print(f"\nSearching for data for Peptide: {peptide_name}")
        encoded_label = peptide_labels_encoding[peptide_name]
        raw_record_details[peptide_name] = []
        loaded_for_peptide = 0

        effective_raw_query = {'peptide_name': peptide_name}
        if raw_db_query:
            effective_raw_query.update(raw_db_query)

        raw_records = raw_db.retrieve_records(query=effective_raw_query)
        raw_record_counts[peptide_name] = len(raw_records) if raw_records else 0

        if not raw_records:
            print(f"  No raw data records found for '{peptide_name}' with query: {effective_raw_query}. Skipping.")
            loaded_record_counts[peptide_name] = 0
            raw_event_counts[peptide_name] = 0
            continue

        print(f"  Found {len(raw_records)} raw records for '{peptide_name}'.")

        for raw_record in raw_records:
            print(f"    Handling raw record: {raw_record.data_file} (ID: {raw_record._id[:8]})")

            sanitized_peptide_name = "".join(
                c if c.isalnum() else '_' for c in raw_record.peptide_name
            ).replace('__', '_').strip('_')
            expected_processed_filename = f"{sanitized_peptide_name}_{raw_record._id[:8]}_{param_hash}.pkl"

            existing_processed_records = processed_events_db.retrieve_processed_records(
                query={'raw_record_id': raw_record._id, 'processed_file': expected_processed_filename}
            )

            selected_processed_record = None
            if existing_processed_records:
                selected_processed_record = existing_processed_records[0]
                print(
                    f"      Existing processed record found: "
                    f"{selected_processed_record.processed_file} (ID: {selected_processed_record._id[:8]})"
                )
            else:
                print("      No existing processed record found with specified parameters. Initiating processing...")
                event_processor_for_new = PeptideTranslocationEvents(raw_record, desired_processing_params)
                newly_processed_record = event_processor_for_new.process_stream(
                    output_dir=processed_events_output_dir
                )
                if newly_processed_record:
                    processed_events_db.add_processed_record(newly_processed_record)
                    selected_processed_record = newly_processed_record
                else:
                    print(f"      Failed to process raw record {raw_record._id}. Skipping.")
                    continue

            pkl_filepath = processed_events_db.get_processed_file_path(selected_processed_record._id)
            event_processor_for_load = PeptideTranslocationEvents(
                raw_record, selected_processed_record.processing_params
            )

            if not event_processor_for_load.load_events(pkl_filepath):
                print(f"      Failed to load events from {os.path.basename(pkl_filepath)}")
                continue

            events_data_from_pkl = event_processor_for_load.get_events_data()
            feature_names_from_pkl = event_processor_for_load.get_feature_names()

            if not (events_data_from_pkl and feature_names_from_pkl):
                print(f"      PKL file {os.path.basename(pkl_filepath)} missing 'events_data' or 'feature_names'. Skipping.")
                continue

            # Assemble current PKL's event-level feature keys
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
                        f"Inconsistent event-level feature names detected in {os.path.basename(pkl_filepath)}. "
                        f"Expected set: {master_feature_set}, Found set: {set(current_keys)}"
                    )
                if current_keys != master_event_level_feature_keys:
                    print(
                        f"      Note: Reordering features in {os.path.basename(pkl_filepath)} "
                        f"to match canonical order from first loaded PKL."
                    )

            # Record-scoped accumulator (prevents N(N+1)/2 duplication)
            current_record_features: list[np.ndarray] = []
            for event_dict in events_data_from_pkl:
                event_features_list = []
                for key in master_event_level_feature_keys:
                    if key in event_dict:
                        feature_value = event_dict[key]
                        if isinstance(feature_value, (list, np.ndarray)):
                            event_features_list.extend(np.asarray(feature_value).flatten().tolist())
                        else:
                            event_features_list.append(feature_value)
                    else:
                        event_features_list.append(np.nan)
                current_record_features.append(np.array(event_features_list, dtype=np.float32))

            if not current_record_features:
                print(f"      PKL file {os.path.basename(pkl_filepath)} contained 0 events after extraction. Skipping.")
                continue

            # Append EXACTLY ONCE for this raw record
            events_by_label[encoded_label].extend(current_record_features)
            loaded_for_peptide += 1
            raw_record_details[peptide_name].append(
                (str(raw_record.data_file), raw_record._id[:8], len(current_record_features))
            )
            print(f"      Events loaded for raw record {raw_record._id[:8]}: {len(current_record_features)}")

        loaded_record_counts[peptide_name] = loaded_for_peptide
        raw_event_counts[peptide_name] = len(events_by_label[encoded_label])
        print(f"  Total deduplicated events accumulated for {peptide_name}: {raw_event_counts[peptide_name]}")

    total_raw_events = sum(raw_event_counts.values())
    print("\n--- Finished Deduplicated Data Loading/Processing ---")
    print(f"Total deduplicated translocation events loaded before downsampling: {total_raw_events}")
    if total_raw_events > 0:
        print(f"Canonical feature count: {len(master_event_level_feature_keys)} event-level features.")

    first_nonempty = next((v[0] for v in events_by_label.values() if v), None)
    if first_nonempty is not None and len(first_nonempty) != len(master_event_level_feature_keys):
        print(
            f"Warning: Feature vector length ({len(first_nonempty)}) differs from "
            f"master_event_level_feature_keys length ({len(master_event_level_feature_keys)}). "
            f"Check for unflattened vector/matrix keys in event_dict."
        )

    metadata = {
        'raw_record_counts': raw_record_counts,
        'loaded_record_counts': loaded_record_counts,
        'raw_event_counts': raw_event_counts,
        'raw_record_details': raw_record_details,
        'total_raw_events': total_raw_events,
    }
    return events_by_label, master_event_level_feature_keys, metadata


def sample_balanced_dataset(
    events_by_label: dict[int, list[np.ndarray]],
    peptide_names_list: list[str],
    peptide_labels_encoding: dict[str, int],
    random_state: int,
    downsample_to_min_events: bool = True,
) -> tuple[np.ndarray, np.ndarray, dict[str, int], str, int]:
    """
    Replicates exact per-seed downsampling behavior from the original loader:
    seeds Python's `random` module once, then calls `random.sample` for each
    peptide in `peptide_names_list` order down to `min_events`.
    """
    counts = {p: len(events_by_label[peptide_labels_encoding[p]]) for p in peptide_names_list}
    active_peptides = [p for p in peptide_names_list if counts[p] > 0]
    if not active_peptides:
        return np.array([]), np.array([]), {p: 0 for p in peptide_names_list}, 'N/A', 0

    min_peptide = min(active_peptides, key=lambda p: counts[p])
    min_events = counts[min_peptide]

    sampled_features: list[np.ndarray] = []
    sampled_labels: list[int] = []
    downsampled_counts: dict[str, int] = {}

    if downsample_to_min_events and min_events > 0:
        random.seed(random_state)
        for p in peptide_names_list:
            lbl = peptide_labels_encoding[p]
            pool = events_by_label[lbl]
            if len(pool) > min_events:
                chosen = random.sample(pool, min_events)
            else:
                chosen = list(pool)
            sampled_features.extend(chosen)
            sampled_labels.extend([lbl] * len(chosen))
            downsampled_counts[p] = len(chosen)
    else:
        for p in peptide_names_list:
            lbl = peptide_labels_encoding[p]
            pool = events_by_label[lbl]
            sampled_features.extend(pool)
            sampled_labels.extend([lbl] * len(pool))
            downsampled_counts[p] = len(pool)

    X = np.array(sampled_features, dtype=np.float32)
    y = np.array(sampled_labels, dtype=np.int32)
    return X, y, downsampled_counts, min_peptide, min_events


# ---------------------------------------------------------------------------
# 2. Diagnostics & Analysis Helpers
# ---------------------------------------------------------------------------
def compute_ala_thr_2x2_stats(cm: np.ndarray, ala_idx: int = 0, thr_idx: int = 3) -> dict:
    """
    Computes conditional 2x2 separation statistics restricted to events that are
    truly Ala or Thr AND predicted as Ala or Thr (per seed, not pooled across splits).
    """
    a_a = int(cm[ala_idx, ala_idx])
    a_t = int(cm[ala_idx, thr_idx])
    t_a = int(cm[thr_idx, ala_idx])
    t_t = int(cm[thr_idx, thr_idx])

    sub = np.array([[a_a, a_t], [t_a, t_t]], dtype=int)
    total = int(sub.sum())
    correct = a_a + t_t

    ala_row_sum = int(cm[ala_idx].sum())
    thr_row_sum = int(cm[thr_idx].sum())

    if total > 0:
        bin_acc = correct / total
        odds_ratio, p_fisher = fisher_exact(sub)
        p_binom = binomtest(correct, total, 0.5).pvalue
    else:
        bin_acc, odds_ratio, p_fisher, p_binom = np.nan, np.nan, np.nan, np.nan

    return {
        'a_a': a_a,
        'a_t': a_t,
        't_a': t_a,
        't_t': t_t,
        'total_2x2': total,
        'correct_2x2': correct,
        'binary_acc': float(bin_acc),
        'odds_ratio': float(odds_ratio),
        'p_fisher': float(p_fisher),
        'p_binom': float(p_binom),
        'ala_recall_7cls': a_a / ala_row_sum if ala_row_sum else np.nan,
        'ala_to_thr_7cls': a_t / ala_row_sum if ala_row_sum else np.nan,
        'thr_recall_7cls': t_t / thr_row_sum if thr_row_sum else np.nan,
        'thr_to_ala_7cls': t_a / thr_row_sum if thr_row_sum else np.nan,
    }


def format_confusion_matrix_text(cm: np.ndarray, class_names: list[str], normalized: bool = False) -> str:
    """Returns an aligned ASCII confusion matrix (raw counts or row-normalized)."""
    col_w = 8
    header = f"{'True/Pred':<11}" + "".join(f"{name:>{col_w}}" for name in class_names)
    if not normalized:
        header += f"{'Total':>{col_w}}"
    sep = "-" * len(header)
    lines = [header, sep]

    for i, name in enumerate(class_names):
        row = cm[i]
        row_sum = int(row.sum())
        if normalized:
            vals = [(r / row_sum if row_sum > 0 else 0.0) for r in row]
            line = f"{name:<11}" + "".join(f"{v:>{col_w}.4f}" for v in vals)
        else:
            line = f"{name:<11}" + "".join(f"{int(v):>{col_w}d}" for v in row) + f"{row_sum:>{col_w}d}"
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Publication-Ready Plotting Functions
# ---------------------------------------------------------------------------
def plot_confusion_matrix_svg(
    cm: np.ndarray,
    class_names: list[str],
    title: str,
    filename: str,
    normalized: bool = False,
) -> None:
    """
    Saves a crisp, manuscript-styled confusion matrix SVG (matches Fig. S2 layout)
    with black cell borders and automatic light/dark text contrast.
    """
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
    ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
    ax.tick_params(axis='x', labelsize=11, rotation=0)
    ax.tick_params(axis='y', labelsize=11, rotation=0)

    plt.tight_layout()
    output_dir = os.path.dirname(filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    plt.savefig(filename, format='svg', bbox_inches='tight', transparent=True)
    plt.close(fig)


def plot_figure3_grouped_f1(
    fig3_df: pd.DataFrame,
    nanopore_list: list[str],
    display_names: dict[str, str],
    peptide_plot_labels: list[str],
    value_col: str,
    err_col: str | None,
    title: str,
    filename: str,
) -> None:
    """
    Generates Figure 3 grouped bar chart matching manuscript color scheme:
    WT (black), F427A (red), F427Y (blue).
    """
    colors = {'PA': 'black', 'PA_F427A': 'red', 'PA_F427Y': 'blue'}
    x = np.arange(len(peptide_plot_labels))
    n_pores = len(nanopore_list)
    bar_width = 0.25 if n_pores == 3 else 0.75 / max(n_pores, 1)

    fig, ax = plt.subplots(figsize=(7.6, 4.4))

    for i, pore in enumerate(nanopore_list):
        sub = fig3_df[fig3_df['Nanopore'] == pore].set_index('Peptide_Short').reindex(peptide_plot_labels)
        vals = sub[value_col].values.astype(float)
        offset = (i - (n_pores - 1) / 2.0) * bar_width
        yerr = sub[err_col].values.astype(float) if (err_col and err_col in sub.columns) else None

        bar_kwargs = {
            'width': bar_width,
            'color': colors.get(pore, None),
            'edgecolor': 'black',
            'linewidth': 0.5,
            'label': display_names.get(pore, pore),
            'zorder': 3,
        }
        if yerr is not None:
            bar_kwargs['yerr'] = yerr
            bar_kwargs['capsize'] = 2.5
            bar_kwargs['error_kw'] = {'elinewidth': 0.9, 'ecolor': '#333333'}
        ax.bar(x + offset, vals, **bar_kwargs)

    chance = 1.0 / len(peptide_plot_labels)
    ax.axhline(chance, color='gray', linestyle='--', linewidth=1.0, zorder=2,
               label=f'Chance ({chance:.3f})')

    ax.set_xticks(x)
    ax.set_xticklabels(peptide_plot_labels, fontsize=11)
    ax.set_xlabel('Guest-host peptide', fontsize=12, labelpad=6)
    ax.set_ylabel('F1-score', fontsize=12, labelpad=6)
    ax.set_ylim(0.0, 1.05)
    ax.set_yticks(np.linspace(0.0, 1.0, 6))
    ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
    ax.grid(axis='y', linestyle=':', linewidth=0.6, alpha=0.6, zorder=0)

    for spine in ('top', 'right', 'left', 'bottom'):
        ax.spines[spine].set_visible(True)
        ax.spines[spine].set_color('black')
        ax.spines[spine].set_linewidth(0.9)

    ax.legend(loc='upper right', frameon=True, facecolor='white', framealpha=0.9,
              fontsize=9.5, ncol=2)

    plt.tight_layout()
    output_dir = os.path.dirname(filename)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    plt.savefig(filename, format='svg', bbox_inches='tight', transparent=True)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Flat Summary Writers (4-decimal precision per nanopore + master file)
# ---------------------------------------------------------------------------
def write_nanopore_summary_txt(
    filepath: str,
    pore: str,
    display_name: str,
    min_event_duration: int,
    seeds: list[int],
    desired_processing_params: dict,
    raw_db_query: dict,
    xgb_params: dict,
    ordered_peptide_names: list[str],
    peptide_plot_labels: list[str],
    metadata: dict,
    downsampled_counts: dict[str, int],
    min_peptide: str,
    min_events: int,
    seed_results: list[dict],
    best_result: dict,
    feature_names: list[str],
    mean_importances: np.ndarray,
    std_importances: np.ndarray,
    elapsed_sec: float,
) -> None:
    """Writes a self-contained, 4-decimal flat .txt report for one nanopore."""
    accs = np.array([r['accuracy'] for r in seed_results], dtype=float)
    precs = np.array([r['macro_precision'] for r in seed_results], dtype=float)
    recs = np.array([r['macro_recall'] for r in seed_results], dtype=float)
    f1s = np.array([r['macro_f1'] for r in seed_results], dtype=float)
    bin_accs = np.array([r['ala_thr']['binary_acc'] for r in seed_results], dtype=float)

    ddof = 1 if len(seed_results) > 1 else 0

    lines: list[str] = []
    lines.append("=" * 88)
    lines.append(f"SINGLE-STAGE XGBOOST (F) SUMMARY — {display_name} ({pore})")
    lines.append("=" * 88)
    lines.append(f"Generated:            {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Runtime (this pore):  {elapsed_sec:.2f} s")
    lines.append(f"Min event duration:   {min_event_duration} ms")
    lines.append(f"Seeds (N={len(seeds)}):          {seeds}")
    lines.append(f"Best seed (by Acc):   {best_result['seed']}  (tie-break: Macro F1, then seed order)")
    lines.append(f"Raw DB query:         {json.dumps(raw_db_query)}")
    lines.append(f"Processing params:    {json.dumps(desired_processing_params)}")
    lines.append(f"XGBoost params:       {json.dumps(xgb_params)}")
    lines.append("")

    # 1. Event counts & downsampling audit
    lines.append("-" * 88)
    lines.append("1. DEDUPLICATED RECORD & EVENT COUNTS (BEFORE / AFTER DOWNSAMPLING)")
    lines.append("-" * 88)
    lines.append(f"{'Peptide':<18} {'RawFiles':>9} {'Loaded':>8} {'RawEvents':>11} {'Downsampled':>13} {'Test(20%)':>11}")
    lines.append("-" * 76)
    test_supports_best = best_result['per_class_support']
    for p in ordered_peptide_names:
        rf = metadata['raw_record_counts'].get(p, 0)
        lf = metadata['loaded_record_counts'].get(p, 0)
        re_cnt = metadata['raw_event_counts'].get(p, 0)
        ds_cnt = downsampled_counts.get(p, 0)
        ts_cnt = int(test_supports_best.get(p, 0))
        lines.append(f"{p:<18} {rf:>9d} {lf:>8d} {re_cnt:>11d} {ds_cnt:>13d} {ts_cnt:>11d}")
    lines.append("-" * 76)
    lines.append(
        f"{'TOTAL':<18} "
        f"{sum(metadata['raw_record_counts'].values()):>9d} "
        f"{sum(metadata['loaded_record_counts'].values()):>8d} "
        f"{metadata['total_raw_events']:>11d} "
        f"{sum(downsampled_counts.values()):>13d} "
        f"{int(sum(test_supports_best.values())):>11d}"
    )
    lines.append(f"Bottleneck peptide:   {min_peptide} ({min_events} events/class)")
    lines.append("")

    # 2. Overall N=5 summary metrics
    lines.append("-" * 88)
    lines.append(f"2. OVERALL METRICS ACROSS N={len(seeds)} SEEDS (4-DECIMAL PRECISION; SAMPLE SD, ddof={ddof})")
    lines.append("-" * 88)
    lines.append(f"{'Metric':<28} {'Mean':>10} {'SD':>10} {'Min':>10} {'Max':>10} {'BestSeed':>10}")
    lines.append("-" * 88)
    lines.append(f"{'Overall Accuracy':<28} {accs.mean():>10.4f} {accs.std(ddof=ddof):>10.4f} {accs.min():>10.4f} {accs.max():>10.4f} {best_result['accuracy']:>10.4f}")
    lines.append(f"{'Macro-averaged Precision':<28} {precs.mean():>10.4f} {precs.std(ddof=ddof):>10.4f} {precs.min():>10.4f} {precs.max():>10.4f} {best_result['macro_precision']:>10.4f}")
    lines.append(f"{'Macro-averaged Recall':<28} {recs.mean():>10.4f} {recs.std(ddof=ddof):>10.4f} {recs.min():>10.4f} {recs.max():>10.4f} {best_result['macro_recall']:>10.4f}")
    lines.append(f"{'Macro-averaged F1-score':<28} {f1s.mean():>10.4f} {f1s.std(ddof=ddof):>10.4f} {f1s.min():>10.4f} {f1s.max():>10.4f} {best_result['macro_f1']:>10.4f}")
    lines.append("")

    lines.append("Per-seed breakdown:")
    lines.append(f"{'Seed':>6} {'Accuracy':>11} {'MacroPrec':>11} {'MacroRec':>11} {'MacroF1':>11} {'AlaThr2x2':>11} {'Note':>8}")
    lines.append("-" * 76)
    for r in seed_results:
        note = "<--BEST" if r['seed'] == best_result['seed'] else ""
        lines.append(
            f"{r['seed']:>6d} {r['accuracy']:>11.4f} {r['macro_precision']:>11.4f} "
            f"{r['macro_recall']:>11.4f} {r['macro_f1']:>11.4f} "
            f"{r['ala_thr']['binary_acc']:>11.4f} {note:>8}"
        )
    lines.append("")

    # 3. Per-peptide metrics (Mean ± SD across N=5 seeds + Best seed)
    lines.append("-" * 88)
    lines.append(f"3. PER-PEPTIDE METRICS (MEAN ± SD ACROSS N={len(seeds)} SEEDS | BEST SEED = {best_result['seed']})")
    lines.append("-" * 88)
    lines.append(
        f"{'Peptide':<9} {'Prec(Mean±SD)':>17} {'Rec(Mean±SD)':>17} "
        f"{'F1(Mean±SD)':>17} {'BestPrec':>9} {'BestRec':>9} {'BestF1':>9}"
    )
    lines.append("-" * 88)
    for full_name, short_name in zip(ordered_peptide_names, peptide_plot_labels):
        p_arr = np.array([r['per_class_precision'][full_name] for r in seed_results], dtype=float)
        r_arr = np.array([r['per_class_recall'][full_name] for r in seed_results], dtype=float)
        f_arr = np.array([r['per_class_f1'][full_name] for r in seed_results], dtype=float)
        p_str = f"{p_arr.mean():.4f} ± {p_arr.std(ddof=ddof):.4f}"
        r_str = f"{r_arr.mean():.4f} ± {r_arr.std(ddof=ddof):.4f}"
        f_str = f"{f_arr.mean():.4f} ± {f_arr.std(ddof=ddof):.4f}"
        lines.append(
            f"{short_name:<9} {p_str:>17} {r_str:>17} {f_str:>17} "
            f"{best_result['per_class_precision'][full_name]:>9.4f} "
            f"{best_result['per_class_recall'][full_name]:>9.4f} "
            f"{best_result['per_class_f1'][full_name]:>9.4f}"
        )
    lines.append("")

    # 4. Conditional Ala vs Thr 2x2 submatrix check
    at = best_result['ala_thr']
    lines.append("-" * 88)
    lines.append(f"4. CONDITIONAL ALA vs. THR 2x2 SUBMATRIX (BEST SEED = {best_result['seed']}; PER-SEED CHECK)")
    lines.append("-" * 88)
    lines.append(f"2x2 submatrix [True/Pred]:     Ala->Ala = {at['a_a']}, Ala->Thr = {at['a_t']} | Thr->Ala = {at['t_a']}, Thr->Thr = {at['t_t']}")
    lines.append(f"Correct / Total (2x2):         {at['correct_2x2']} / {at['total_2x2']}  (Binary accuracy = {at['binary_acc']:.4f})")
    lines.append(f"Fisher's exact test:           OR = {at['odds_ratio']:.4f}, p = {at['p_fisher']:.4e}")
    lines.append(f"Two-sided binomial (vs 0.50):  p = {at['p_binom']:.4e}")
    lines.append(
        f"7-class Ala / Thr rows:        Ala->Ala = {at['ala_recall_7cls']:.4f}, Ala->Thr = {at['ala_to_thr_7cls']:.4f} | "
        f"Thr->Thr = {at['thr_recall_7cls']:.4f}, Thr->Ala = {at['thr_to_ala_7cls']:.4f}"
    )
    lines.append(
        f"Across N={len(seeds)} seeds (2x2 acc):   Mean = {bin_accs.mean():.4f} ± {bin_accs.std(ddof=ddof):.4f} "
        f"(min = {bin_accs.min():.4f}, max = {bin_accs.max():.4f})"
    )
    lines.append("")

    # 5. Best confusion matrix (counts + normalized)
    lines.append("-" * 88)
    lines.append(f"5. BEST CONFUSION MATRIX — SEED {best_result['seed']} (RAW TEST COUNTS)")
    lines.append("-" * 88)
    lines.append(format_confusion_matrix_text(best_result['cm'], peptide_plot_labels, normalized=False))
    lines.append("")
    lines.append(f"BEST CONFUSION MATRIX — SEED {best_result['seed']} (ROW-NORMALIZED PROPORTIONS)")
    lines.append("-" * 88)
    lines.append(format_confusion_matrix_text(best_result['cm'], peptide_plot_labels, normalized=True))
    lines.append("")

    # 6. Full sklearn classification report for best seed (4 decimals)
    lines.append("-" * 88)
    lines.append(f"6. FULL CLASSIFICATION REPORT — BEST SEED {best_result['seed']} (digits=4)")
    lines.append("-" * 88)
    lines.append(best_result['classification_report_txt'].rstrip())
    lines.append("")

    # 7. Per-seed classification reports (for complete audit trail)
    lines.append("-" * 88)
    lines.append("7. INDIVIDUAL CLASSIFICATION REPORTS — ALL SEEDS (digits=4)")
    lines.append("-" * 88)
    for r in seed_results:
        lines.append(f"\n[Seed {r['seed']}] Accuracy = {r['accuracy']:.4f} | Macro F1 = {r['macro_f1']:.4f}")
        lines.append(r['classification_report_txt'].rstrip())
    lines.append("")

    # 8. Feature importances (Mean ± SD Gain across N=5 seeds + Best seed Gain)
    lines.append("-" * 88)
    lines.append(f"8. FEATURE IMPORTANCES RANKED BY MEAN GAIN (1 TO {len(feature_names)})")
    lines.append("-" * 88)
    ranked_idx = np.argsort(mean_importances)[::-1]
    best_imp = best_result['feature_importances']
    lines.append(f"{'Rank':>4}  {'Feature':<38} {'MeanGain':>10} {'SD':>10} {'BestSeedGain':>14}")
    lines.append("-" * 88)
    for rank, idx in enumerate(ranked_idx, start=1):
        fname = feature_names[idx] if idx < len(feature_names) else f"feature_{idx}"
        lines.append(
            f"{rank:>4d}  {fname:<38} {mean_importances[idx]:>10.6f} "
            f"{std_importances[idx]:>10.6f} {best_imp[idx]:>14.6f}"
        )
    lines.append("")

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


def write_master_summary_txt(
    filepath: str,
    nanopore_list: list[str],
    display_names: dict[str, str],
    peptide_plot_labels: list[str],
    table_s1_df: pd.DataFrame,
    fig3_df: pd.DataFrame,
    counts_df: pd.DataFrame,
    all_pore_summaries: dict[str, dict],
    min_event_duration: int,
    seeds: list[int],
    total_elapsed: float,
) -> None:
    """Writes a single combined master overview for Table S1 and Figure 3."""
    lines: list[str] = []
    lines.append("=" * 98)
    lines.append(f"MASTER SINGLE-STAGE XGBOOST (F) SUMMARY — ALL F427X NANOPORES ({min_event_duration} ms, N={len(seeds)})")
    lines.append("=" * 98)
    lines.append(f"Generated:      {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total runtime:  {total_elapsed:.2f} s")
    lines.append(f"Nanopores:      {nanopore_list}")
    lines.append(f"Seeds:          {seeds}")
    lines.append("")

    lines.append("-" * 98)
    lines.append("TABLE S1 PREVIEW — OVERALL (MEAN ± SD) & BEST-SEED PER-CLASS F1-SCORES")
    lines.append("-" * 98)
    lines.append(
        f"{'Pore':<8} {'Accuracy (Mean±SD)':<20} {'Macro F1 (Mean±SD)':<20} "
        + " ".join(f"{lbl:>7}" for lbl in peptide_plot_labels)
    )
    lines.append("-" * 98)
    for _, row in table_s1_df.iterrows():
        acc_str = f"{row['Acc_Mean']:.4f} ± {row['Acc_SD']:.4f}"
        f1_str = f"{row['MacroF1_Mean']:.4f} ± {row['MacroF1_SD']:.4f}"
        cls_vals = " ".join(f"{row[f'BestF1_{lbl}']:>7.4f}" for lbl in peptide_plot_labels)
        lines.append(f"{row['Display_Name']:<8} {acc_str:<20} {f1_str:<20} {cls_vals}")
    lines.append("")

    lines.append("-" * 98)
    lines.append("TABLE S1 ALT VIEW — MEAN ± SD PER-CLASS F1-SCORES ACROSS ALL N=5 SEEDS")
    lines.append("-" * 98)
    for pore in nanopore_list:
        dname = display_names[pore]
        sub = fig3_df[fig3_df['Nanopore'] == pore].set_index('Peptide_Short').reindex(peptide_plot_labels)
        parts = [f"{lbl}: {sub.loc[lbl, 'F1_Mean']:.4f} ± {sub.loc[lbl, 'F1_SD']:.4f}" for lbl in peptide_plot_labels]
        lines.append(f"{dname:<8} | " + " | ".join(parts[:4]))
        lines.append(f"{'':<8} | " + " | ".join(parts[4:]))
    lines.append("")

    lines.append("-" * 98)
    lines.append("ALA vs. THR CONDITIONAL 2x2 COMPARISON (BEST SEED PER PORE)")
    lines.append("-" * 98)
    lines.append(
        f"{'Pore':<8} {'BestSeed':>8} {'Ala->Ala':>9} {'Ala->Thr':>9} {'Thr->Ala':>9} {'Thr->Thr':>9} "
        f"{'2x2Acc':>8} {'OR':>8} {'Fisher_p':>11} {'Mean2x2±SD':>16}"
    )
    lines.append("-" * 98)
    for pore in nanopore_list:
        info = all_pore_summaries[pore]
        at = info['best_result']['ala_thr']
        b_arr = np.array([r['ala_thr']['binary_acc'] for r in info['seed_results']], dtype=float)
        ddof = 1 if len(b_arr) > 1 else 0
        mean_str = f"{b_arr.mean():.4f} ± {b_arr.std(ddof=ddof):.4f}"
        lines.append(
            f"{display_names[pore]:<8} {info['best_result']['seed']:>8d} "
            f"{at['a_a']:>9d} {at['a_t']:>9d} {at['t_a']:>9d} {at['t_t']:>9d} "
            f"{at['binary_acc']:>8.4f} {at['odds_ratio']:>8.2f} {at['p_fisher']:>11.3e} "
            f"{mean_str:>16}"
        )
    lines.append("")

    lines.append("-" * 98)
    lines.append(f"DEDUPLICATED EVENT COUNTS SUMMARY ({min_event_duration} ms CUTOFF)")
    lines.append("-" * 98)
    for pore in nanopore_list:
        sub = counts_df[counts_df['Nanopore'] == pore]
        raw_sum = int(sub['Raw_Events'].sum())
        ds_each = int(sub['Downsampled_Events'].iloc[0]) if len(sub) else 0
        min_pep = sub['Bottleneck_Peptide'].iloc[0] if len(sub) else 'N/A'
        n_files = int(sub['Raw_Files'].sum())
        lines.append(
            f"{display_names[pore]:<8} | Files: {n_files:>3d} | Total Raw Events: {raw_sum:>6d} | "
            f"Balanced: {ds_each:>4d}/class ({ds_each * len(peptide_plot_labels):>5d} total) | Bottleneck: {min_pep}"
        )
    lines.append("")

    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 5. Main Execution Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    t_global_start = time.time()

    nanopore_list = ['PA', 'PA_F427A', 'PA_F427Y']
    display_names = {'PA': 'WT', 'PA_F427A': 'F427A', 'PA_F427Y': 'F427Y'}
    seeds = [42, 32, 22, 12, 2]
    min_event_duration = 15  # ms
    downsample_to_min_events = True
    test_size = 0.2

    processed_data_output_dir = os.path.join(SCRIPT_DIR, 'processed_data')
    plots_output_dir = os.path.join(SCRIPT_DIR, 'plots')
    results_output_dir = os.path.join(SCRIPT_DIR, 'results')
    for d in (processed_data_output_dir, plots_output_dir, results_output_dir):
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
    ordered_peptide_names = list(peptide_labels_encoding.keys())
    label_indices = [peptide_labels_encoding[p] for p in ordered_peptide_names]
    peptide_plot_labels = ['Ala', 'Leu', 'Phe', 'Thr', 'Trp', 'TrpDL', 'Tyr']
    short_map = dict(zip(ordered_peptide_names, peptide_plot_labels))

    desired_processing_params = {
        'high_pass_cutoff_frequency': 0,
        'filter_order': 3,
        'polynomial_degree': 2,
        'apply_polynomial_correction': True,
        'sampling_rate_hz': 400,
        'min_event_duration_ms': min_event_duration,
        'low_pass_filter_type': 'none',
        'low_pass_filter_params': {
            'bessel': {'cutoff_hz': 250, 'order': 4},
            'median': {'window_size': 3},
        },
    }

    base_xgb_params = {
        'objective': 'multi:softmax',
        'num_class': len(ordered_peptide_names),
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
        'eval_metric': 'merror',
    }

    print("=" * 88)
    print(f"F427X SINGLE-STAGE XGBOOST (F) PIPELINE — {min_event_duration} ms, N={len(seeds)} SEEDS")
    print(f"Nanopores: {nanopore_list}")
    print(f"Seeds:     {seeds}")
    print("=" * 88)

    table_s1_rows: list[dict] = []
    fig3_rows: list[dict] = []
    counts_rows: list[dict] = []
    all_seeds_rows: list[dict] = []
    all_pore_summaries: dict[str, dict] = {}
    successful_pores: list[str] = []

    for pore in nanopore_list:
        t_pore_start = time.time()
        dname = display_names.get(pore, pore)

        print("\n" + "#" * 88)
        print(f"# PROCESSING NANOPORE: {dname} ({pore}) | min_event_duration = {min_event_duration} ms")
        print("#" * 88)

        raw_db_query = {
            'experimental': True,
            'nanopore_name': pore,
            'voltage': 70,
            'time_sampling': 400,
            'peptide_conc': {'$gte': 5, '$lte': 20},
        }

        events_by_label, feature_names, metadata = load_raw_pool_from_database(
            peptide_names_list=ordered_peptide_names,
            peptide_labels_encoding=peptide_labels_encoding,
            desired_processing_params=desired_processing_params,
            raw_db_query=raw_db_query,
            processed_events_output_dir=processed_data_output_dir,
        )

        if metadata['total_raw_events'] == 0:
            print(f"ERROR: No events loaded for {pore}. Skipping to next nanopore.")
            continue

        missing_classes = [p for p in ordered_peptide_names if metadata['raw_event_counts'][p] == 0]
        if missing_classes:
            print(f"ERROR: Missing peptides for {pore}: {missing_classes}. Skipping to avoid mismatched num_class.")
            continue

        seed_results: list[dict] = []
        last_downsampled_counts: dict[str, int] = {}
        last_min_peptide = 'N/A'
        last_min_events = 0

        for seed in seeds:
            print(f"\n--- [{dname} | {pore}] Seed {seed} ---")
            all_features, all_labels, ds_counts, min_pep, min_ev = sample_balanced_dataset(
                events_by_label=events_by_label,
                peptide_names_list=ordered_peptide_names,
                peptide_labels_encoding=peptide_labels_encoding,
                random_state=seed,
                downsample_to_min_events=downsample_to_min_events,
            )
            last_downsampled_counts = ds_counts
            last_min_peptide = min_pep
            last_min_events = min_ev
            print(f"  Balanced dataset: {min_ev}/class (bottleneck: {min_pep}), total = {len(all_labels)}")

            X_train, X_test, y_train, y_test = train_test_split(
                all_features,
                all_labels,
                test_size=test_size,
                random_state=seed,
                stratify=all_labels,
            )

            xgbc = xgb.XGBClassifier(**base_xgb_params, random_state=seed)
            xgbc.fit(X_train, y_train)
            predictions = xgbc.predict(X_test)

            cm = confusion_matrix(y_test, predictions, labels=label_indices)
            acc = float(accuracy_score(y_test, predictions))
            prec_macro = float(precision_score(y_test, predictions, average='macro', zero_division=0))
            rec_macro = float(recall_score(y_test, predictions, average='macro', zero_division=0))
            f1_macro = float(f1_score(y_test, predictions, average='macro', zero_division=0))

            report_dict = classification_report(
                y_test,
                predictions,
                labels=label_indices,
                target_names=ordered_peptide_names,
                output_dict=True,
                zero_division=0,
            )
            report_txt = classification_report(
                y_test,
                predictions,
                labels=label_indices,
                target_names=ordered_peptide_names,
                digits=4,
                zero_division=0,
            )

            ala_thr_stats = compute_ala_thr_2x2_stats(cm, ala_idx=0, thr_idx=3)

            res = {
                'seed': seed,
                'accuracy': acc,
                'macro_precision': prec_macro,
                'macro_recall': rec_macro,
                'macro_f1': f1_macro,
                'cm': cm,
                'report_dict': report_dict,
                'classification_report_txt': report_txt,
                'per_class_precision': {p: float(report_dict[p]['precision']) for p in ordered_peptide_names},
                'per_class_recall': {p: float(report_dict[p]['recall']) for p in ordered_peptide_names},
                'per_class_f1': {p: float(report_dict[p]['f1-score']) for p in ordered_peptide_names},
                'per_class_support': {p: int(report_dict[p]['support']) for p in ordered_peptide_names},
                'feature_importances': np.array(xgbc.feature_importances_, dtype=float),
                'ala_thr': ala_thr_stats,
            }
            seed_results.append(res)

            print(
                f"  Acc = {acc:.4f} | Macro Prec = {prec_macro:.4f} | "
                f"Macro Rec = {rec_macro:.4f} | Macro F1 = {f1_macro:.4f} | "
                f"Ala/Thr 2x2 = {ala_thr_stats['correct_2x2']}/{ala_thr_stats['total_2x2']} "
                f"({ala_thr_stats['binary_acc']:.4f}, p={ala_thr_stats['p_fisher']:.2e})"
            )

            seed_row = {
                'Nanopore': pore,
                'Display_Name': dname,
                'Seed': seed,
                'Min_Duration_ms': min_event_duration,
                'Downsampled_Per_Class': min_ev,
                'Test_Total': int(len(y_test)),
                'Accuracy': round(acc, 4),
                'Macro_Precision': round(prec_macro, 4),
                'Macro_Recall': round(rec_macro, 4),
                'Macro_F1': round(f1_macro, 4),
                'AlaThr_2x2_Acc': round(ala_thr_stats['binary_acc'], 4),
                'AlaThr_Fisher_p': ala_thr_stats['p_fisher'],
            }
            for p in ordered_peptide_names:
                seed_row[f'F1_{short_map[p]}'] = round(res['per_class_f1'][p], 4)
            all_seeds_rows.append(seed_row)

        best_result = max(
            seed_results,
            key=lambda r: (r['accuracy'], r['macro_f1'], -seeds.index(r['seed'])),
        )
        print(
            f"\n>>> BEST SEED FOR {dname} ({pore}): Seed {best_result['seed']} "
            f"(Accuracy = {best_result['accuracy']:.4f}, Macro F1 = {best_result['macro_f1']:.4f})"
        )

        imp_matrix = np.vstack([r['feature_importances'] for r in seed_results])
        ddof = 1 if len(seed_results) > 1 else 0
        mean_imp = imp_matrix.mean(axis=0)
        std_imp = imp_matrix.std(axis=0, ddof=ddof)

        cm_norm_path = os.path.join(
            plots_output_dir,
            f"xgboost_{pore}_cm_norm_best_seed{best_result['seed']}_{min_event_duration}ms.svg",
        )
        cm_counts_path = os.path.join(
            plots_output_dir,
            f"xgboost_{pore}_cm_counts_best_seed{best_result['seed']}_{min_event_duration}ms.svg",
        )
        plot_confusion_matrix_svg(
            best_result['cm'],
            peptide_plot_labels,
            title=f"{dname} (Seed {best_result['seed']}, {min_event_duration} ms, Acc={best_result['accuracy']:.4f})",
            filename=cm_norm_path,
            normalized=True,
        )
        plot_confusion_matrix_svg(
            best_result['cm'],
            peptide_plot_labels,
            title=f"{dname} Counts (Seed {best_result['seed']}, {min_event_duration} ms, N={int(best_result['cm'].sum())})",
            filename=cm_counts_path,
            normalized=False,
        )
        print(f"  Saved normalized CM plot: {cm_norm_path}")
        print(f"  Saved raw-count CM plot:  {cm_counts_path}")

        pore_elapsed = time.time() - t_pore_start
        txt_summary_path = os.path.join(results_output_dir, f"xgboost_{pore}_summary_{min_event_duration}ms.txt")
        write_nanopore_summary_txt(
            filepath=txt_summary_path,
            pore=pore,
            display_name=dname,
            min_event_duration=min_event_duration,
            seeds=seeds,
            desired_processing_params=desired_processing_params,
            raw_db_query=raw_db_query,
            xgb_params=base_xgb_params,
            ordered_peptide_names=ordered_peptide_names,
            peptide_plot_labels=peptide_plot_labels,
            metadata=metadata,
            downsampled_counts=last_downsampled_counts,
            min_peptide=last_min_peptide,
            min_events=last_min_events,
            seed_results=seed_results,
            best_result=best_result,
            feature_names=feature_names,
            mean_importances=mean_imp,
            std_importances=std_imp,
            elapsed_sec=pore_elapsed,
        )
        print(f"  Saved flat summary TXT:   {txt_summary_path}")

        accs = np.array([r['accuracy'] for r in seed_results], dtype=float)
        precs = np.array([r['macro_precision'] for r in seed_results], dtype=float)
        recs = np.array([r['macro_recall'] for r in seed_results], dtype=float)
        f1s = np.array([r['macro_f1'] for r in seed_results], dtype=float)

        s1_row = {
            'Nanopore': pore,
            'Display_Name': dname,
            'Best_Seed': best_result['seed'],
            'Min_Duration_ms': min_event_duration,
            'N_Seeds': len(seeds),
            'Total_Raw_Events': metadata['total_raw_events'],
            'Downsampled_Per_Class': last_min_events,
            'Bottleneck_Peptide': last_min_peptide,
            'Acc_Mean': round(float(accs.mean()), 4),
            'Acc_SD': round(float(accs.std(ddof=ddof)), 4),
            'MacroPrec_Mean': round(float(precs.mean()), 4),
            'MacroPrec_SD': round(float(precs.std(ddof=ddof)), 4),
            'MacroRec_Mean': round(float(recs.mean()), 4),
            'MacroRec_SD': round(float(recs.std(ddof=ddof)), 4),
            'MacroF1_Mean': round(float(f1s.mean()), 4),
            'MacroF1_SD': round(float(f1s.std(ddof=ddof)), 4),
            'Best_Acc': round(best_result['accuracy'], 4),
            'Best_MacroF1': round(best_result['macro_f1'], 4),
        }
        for p in ordered_peptide_names:
            lbl = short_map[p]
            p_vals = np.array([r['per_class_precision'][p] for r in seed_results], dtype=float)
            r_vals = np.array([r['per_class_recall'][p] for r in seed_results], dtype=float)
            f_vals = np.array([r['per_class_f1'][p] for r in seed_results], dtype=float)
            s1_row[f'BestF1_{lbl}'] = round(best_result['per_class_f1'][p], 4)
            s1_row[f'MeanF1_{lbl}'] = round(float(f_vals.mean()), 4)
            s1_row[f'SDF1_{lbl}'] = round(float(f_vals.std(ddof=ddof)), 4)

            fig3_rows.append({
                'Nanopore': pore,
                'Display_Name': dname,
                'Peptide': p,
                'Peptide_Short': lbl,
                'Best_Seed': best_result['seed'],
                'F1_Best': round(best_result['per_class_f1'][p], 4),
                'F1_Mean': round(float(f_vals.mean()), 4),
                'F1_SD': round(float(f_vals.std(ddof=ddof)), 4),
                'Prec_Best': round(best_result['per_class_precision'][p], 4),
                'Prec_Mean': round(float(p_vals.mean()), 4),
                'Prec_SD': round(float(p_vals.std(ddof=ddof)), 4),
                'Rec_Best': round(best_result['per_class_recall'][p], 4),
                'Rec_Mean': round(float(r_vals.mean()), 4),
                'Rec_SD': round(float(r_vals.std(ddof=ddof)), 4),
            })

            counts_rows.append({
                'Nanopore': pore,
                'Display_Name': dname,
                'Peptide': p,
                'Peptide_Short': lbl,
                'Raw_Files': metadata['raw_record_counts'][p],
                'Loaded_Files': metadata['loaded_record_counts'][p],
                'Raw_Events': metadata['raw_event_counts'][p],
                'Downsampled_Events': last_downsampled_counts[p],
                'Bottleneck_Peptide': last_min_peptide,
                'Test_Support_Best': best_result['per_class_support'][p],
            })

        table_s1_rows.append(s1_row)
        all_pore_summaries[pore] = {
            'seed_results': seed_results,
            'best_result': best_result,
            'metadata': metadata,
        }
        successful_pores.append(pore)

    if not successful_pores:
        print("\nERROR: No nanopores completed successfully. Exiting.")
        sys.exit(1)

    table_s1_df = pd.DataFrame(table_s1_rows)
    fig3_df = pd.DataFrame(fig3_rows)
    counts_df = pd.DataFrame(counts_rows)
    all_seeds_df = pd.DataFrame(all_seeds_rows)

    s1_csv = os.path.join(results_output_dir, f'table_s1_summary_{min_event_duration}ms.csv')
    fig3_csv = os.path.join(results_output_dir, f'figure3_per_peptide_f1_summary_{min_event_duration}ms.csv')
    counts_csv = os.path.join(results_output_dir, f'table_event_counts_{min_event_duration}ms.csv')
    seeds_csv = os.path.join(results_output_dir, f'all_seeds_metrics_{min_event_duration}ms.csv')

    table_s1_df.to_csv(s1_csv, index=False, float_format='%.4f')
    fig3_df.to_csv(fig3_csv, index=False, float_format='%.4f')
    counts_df.to_csv(counts_csv, index=False)
    all_seeds_df.to_csv(seeds_csv, index=False)

    fig3_best_svg = os.path.join(plots_output_dir, f'figure3_per_peptide_f1_best_{min_event_duration}ms.svg')
    fig3_mean_svg = os.path.join(plots_output_dir, f'figure3_per_peptide_f1_mean_sd_{min_event_duration}ms.svg')

    plot_figure3_grouped_f1(
        fig3_df=fig3_df,
        nanopore_list=successful_pores,
        display_names=display_names,
        peptide_plot_labels=peptide_plot_labels,
        value_col='F1_Best',
        err_col=None,
        title=f'Per-peptide F1-scores (Best of N={len(seeds)} seeds, {min_event_duration} ms)',
        filename=fig3_best_svg,
    )
    plot_figure3_grouped_f1(
        fig3_df=fig3_df,
        nanopore_list=successful_pores,
        display_names=display_names,
        peptide_plot_labels=peptide_plot_labels,
        value_col='F1_Mean',
        err_col='F1_SD',
        title=f'Per-peptide F1-scores (Mean ± SD, N={len(seeds)} seeds, {min_event_duration} ms)',
        filename=fig3_mean_svg,
    )

    total_elapsed = time.time() - t_global_start
    master_txt = os.path.join(results_output_dir, f'all_nanopores_summary_{min_event_duration}ms.txt')
    write_master_summary_txt(
        filepath=master_txt,
        nanopore_list=successful_pores,
        display_names=display_names,
        peptide_plot_labels=peptide_plot_labels,
        table_s1_df=table_s1_df,
        fig3_df=fig3_df,
        counts_df=counts_df,
        all_pore_summaries=all_pore_summaries,
        min_event_duration=min_event_duration,
        seeds=seeds,
        total_elapsed=total_elapsed,
    )

    print("\n" + "=" * 88)
    print(f"PIPELINE COMPLETE in {total_elapsed:.2f} s")
    print("=" * 88)
    print("Results saved to ./results/:")
    print(f"  - {os.path.basename(master_txt)}")
    for pore in successful_pores:
        print(f"  - xgboost_{pore}_summary_{min_event_duration}ms.txt")
    print(f"  - {os.path.basename(s1_csv)}")
    print(f"  - {os.path.basename(fig3_csv)}")
    print(f"  - {os.path.basename(counts_csv)}")
    print(f"  - {os.path.basename(seeds_csv)}")
    print("Plots saved to ./plots/:")
    for pore in successful_pores:
        bseed = all_pore_summaries[pore]['best_result']['seed']
        print(f"  - xgboost_{pore}_cm_norm_best_seed{bseed}_{min_event_duration}ms.svg")
        print(f"  - xgboost_{pore}_cm_counts_best_seed{bseed}_{min_event_duration}ms.svg")
    print(f"  - {os.path.basename(fig3_best_svg)}")
    print(f"  - {os.path.basename(fig3_mean_svg)}")


if __name__ == '__main__':
    main()
