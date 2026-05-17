#!/usr/bin/env python3
"""data_loader.py — F11-specific data loading on top of `ember2024_parquet_loader`.

Provides:
- `load_train_with_weeks` — train data + per-sample week_id for filtering
- `apply_window_filter` — restrict samples to the last `w` weeks
- `apply_sliding_window` — keep samples within `[start_week, start_week + size)`
- `load_test` — test set (weeks 52-63)
- `load_challenge_mixed` — 270K test benign + 4,868 challenge malware for FPR-thresholded eval
- `make_train_val_split` — 10% stratified validation split (Joyce KDD'25 convention)

All loaders default to `PE_FILE_TYPES = [win32, win64, dot_net]` per project config.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ember2024_parquet_loader import (
    load_parquet,
    extract_features,
    FEATURE_COLS,
)
from config import (
    PE_FILE_TYPES,
    PROTOTYPE_TRAIN_SUBSAMPLE_FRACTION,
    PROTOTYPE_TEST_SUBSAMPLE_FRACTION,
    CHALLENGE_BENIGN_N,
    VAL_FRACTION,
)

logger = logging.getLogger(__name__)


# ── Train + week_id ───────────────────────────────────────────────────────────
def load_train_with_weeks(
    parquet_dir: str,
    file_types: Optional[List[str]] = None,
    prototype: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load full training data with week_id metadata for window filtering.

    Returns: (X, y, week_ids, file_type_arr)
    """
    if file_types is None:
        file_types = PE_FILE_TYPES

    cols_needed = FEATURE_COLS + ["label", "file_type", "week_id"]
    df = load_parquet(parquet_dir, "train", file_types, columns=cols_needed)

    if prototype:
        df = df.sample(fraction=PROTOTYPE_TRAIN_SUBSAMPLE_FRACTION, seed=42)
        logger.info(f"[LOAD] Prototype mode: subsampled to {len(df):,} train samples")

    X = extract_features(df)
    y = df["label"].to_numpy().astype(np.int32)
    week_ids = df["week_id"].to_numpy().astype(np.int32)
    file_type_arr = df["file_type"].to_list()

    n_ben = int((y == 0).sum())
    n_mal = int((y == 1).sum())
    logger.info(
        f"[LOAD] Train: X={X.shape}, benign={n_ben:,}, malware={n_mal:,}, "
        f"weeks=[{week_ids.min()}..{week_ids.max()}]"
    )
    return X, y, week_ids, file_type_arr


def apply_window_filter(
    X: np.ndarray,
    y: np.ndarray,
    week_ids: np.ndarray,
    window_weeks: int,
    train_week_max: int = 51,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep samples from the last `window_weeks` weeks of training.

    For window w, keeps samples with week_id >= (train_week_max + 1 - w).
    E.g., w=12 with train_week_max=51 → keep weeks 40..51.
    """
    cutoff = train_week_max + 1 - window_weeks  # inclusive lower bound
    mask = week_ids >= cutoff
    n_kept = int(mask.sum())
    logger.info(
        f"[WINDOW] w={window_weeks} weeks [cutoff>={cutoff}]: "
        f"kept {n_kept:,}/{len(y):,} samples ({100*n_kept/len(y):.1f}%)"
    )
    return X[mask], y[mask], week_ids[mask]


def apply_sliding_window(
    X: np.ndarray,
    y: np.ndarray,
    week_ids: np.ndarray,
    start_week: int,
    size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep samples in [start_week, start_week + size). For Exp 3 sliding-position."""
    end_week_exclusive = start_week + size
    mask = (week_ids >= start_week) & (week_ids < end_week_exclusive)
    n_kept = int(mask.sum())
    logger.info(
        f"[SLIDING] [w{start_week:02d}-{end_week_exclusive-1:02d}]: "
        f"kept {n_kept:,}/{len(y):,} samples"
    )
    return X[mask], y[mask], week_ids[mask]


# ── Test ──────────────────────────────────────────────────────────────────────
def load_test(
    parquet_dir: str,
    file_types: Optional[List[str]] = None,
    prototype: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load test set."""
    if file_types is None:
        file_types = PE_FILE_TYPES

    df = load_parquet(parquet_dir, "test", file_types)
    if prototype:
        df = df.sample(fraction=PROTOTYPE_TEST_SUBSAMPLE_FRACTION, seed=42)
        logger.info(f"[LOAD] Prototype mode: subsampled to {len(df):,} test samples")

    X = extract_features(df)
    y = df["label"].to_numpy().astype(np.int32)
    file_type_arr = df["file_type"].to_list()

    n_ben = int((y == 0).sum())
    n_mal = int((y == 1).sum())
    logger.info(f"[LOAD] Test: X={X.shape}, benign={n_ben:,}, malware={n_mal:,}")
    return X, y, file_type_arr


# ── Challenge mixed eval set ─────────────────────────────────────────────────
def load_challenge_mixed(
    parquet_dir: str,
    file_types: Optional[List[str]] = None,
    benign_n: Optional[int] = None,
    prototype: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Mixed evaluation set: N test-benign + all challenge-malware.

    Per manuscript Section 3.2: 270K benign + 4,868 challenge malware = 274,868.
    The mixed set lets us compute meaningful FPR thresholds for challenge eval.

    Returns: (X_mixed, y_mixed, n_benign, n_challenge)
    """
    if file_types is None:
        file_types = PE_FILE_TYPES
    if benign_n is None:
        benign_n = CHALLENGE_BENIGN_N

    # Test benign (sample from test set with label==0)
    df_test = load_parquet(parquet_dir, "test", file_types)
    df_ben = df_test.filter(df_test["label"] == 0)
    if prototype:
        benign_n = min(benign_n, 5_000)
    if len(df_ben) > benign_n:
        df_ben = df_ben.sample(n=benign_n, seed=seed)

    X_ben = extract_features(df_ben)
    y_ben = np.zeros(len(X_ben), dtype=np.int32)

    # Challenge malware (all)
    df_ch = load_parquet(parquet_dir, "challenge", file_types)
    X_ch = extract_features(df_ch)
    y_ch = np.ones(len(X_ch), dtype=np.int32)

    X_mixed = np.vstack([X_ben, X_ch])
    y_mixed = np.concatenate([y_ben, y_ch])

    logger.info(
        f"[LOAD] Challenge mixed: X={X_mixed.shape}, "
        f"benign={len(X_ben):,}, challenge={len(X_ch):,}"
    )
    return X_mixed, y_mixed, len(X_ben), len(X_ch)


# ── Train/val split ───────────────────────────────────────────────────────────
def make_train_val_split(
    X: np.ndarray,
    y: np.ndarray,
    val_fraction: float = VAL_FRACTION,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stratified 90/10 train/val split per Joyce KDD'25 convention."""
    from sklearn.model_selection import train_test_split
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=val_fraction, stratify=y, random_state=seed
    )
    logger.info(
        f"[SPLIT] {1-val_fraction:.0%}/{val_fraction:.0%}: "
        f"train={len(y_tr):,} (mal={int(y_tr.sum()):,}), "
        f"val={len(y_val):,} (mal={int(y_val.sum()):,})"
    )
    return X_tr, X_val, y_tr, y_val
