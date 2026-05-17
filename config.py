#!/usr/bin/env python3
"""config.py — Frozen hyperparameters for F11 (Less Data, More Tuning).

All numbers here will appear in the IEEE Access manuscript. Do NOT mutate at
runtime; override via CLI flags if needed. Any parameter change requires a
bump in RUN_TAG so prior results remain traceable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

RUN_TAG = "ieee_access_v1_2026_05"

# ── Data ─────────────────────────────────────────────────────────────────────
PARQUET_DIR_DEFAULT_LINUX = "/home/apps/parquet_clean-week"
PARQUET_DIR_DEFAULT_WINDOWS = "E:/project_data/parquet_clean-week"
PE_FILE_TYPES: List[str] = ["win32", "win64", "dot_net"]

# Train weeks 0..51, test weeks 52..63 (per EMBER2024 KDD'25)
TRAIN_WEEK_MIN: int = 0
TRAIN_WEEK_MAX: int = 51
N_TRAIN_WEEKS: int = TRAIN_WEEK_MAX - TRAIN_WEEK_MIN + 1  # = 52

# ── Seeds (project standard, declared in manuscript Section 3.4) ─────────────
# Source: memory `project_seeds_convention.md`
SEEDS: List[int] = [42, 123, 456, 789, 1011, 2026, 3141, 4242, 5555, 6789]
PROTOTYPE_SEEDS: List[int] = [42, 123]

# ── Temporal window experiment (Exp 2) ──────────────────────────────────────
# Manuscript Table 4: window sweep
WINDOW_SIZES: List[int] = [4, 8, 12, 16, 24, 36, 52]
PROTOTYPE_WINDOW_SIZES: List[int] = [12, 52]
OPTIMAL_WINDOW: int = 12  # Manuscript main finding

# ── Sliding window experiment (Exp 3) ───────────────────────────────────────
# Manuscript Section 4.3: 12w sliding position across 0-51
SLIDING_WINDOW_SIZE: int = 12
SLIDING_STEP: int = 1  # start week increment (0, 1, 2, ..., 40)
SLIDING_START_WEEKS: List[int] = list(range(0, N_TRAIN_WEEKS - SLIDING_WINDOW_SIZE + 1))  # 0..40

# ── Continual fine-tuning experiment (Exp 4) ────────────────────────────────
# Manuscript Section 5: 4-week batches, warm-start via init_model
BATCH_WEEKS: int = 4
N_BATCHES: int = 10  # 40 weeks of incremental updates (weeks 12-51)
WARMSTART_INITIAL_WINDOW: int = 12  # Pre-train on first 12 weeks before fine-tuning

# ── Replay buffer experiment (Exp 5) ────────────────────────────────────────
REPLAY_FRACTIONS: List[float] = [0.05, 0.10, 0.20, 0.50]

# ── Temporal decay weighting (Exp 6) ────────────────────────────────────────
DECAY_HALF_LIVES: List[int] = [4, 8, 12, 26]  # weeks

# ── LightGBM Baseline-B parameters (Joyce KDD'25 github lgbm_config.json) ───
# Per memory `feedback_baseline_only_B.md`: ONLY Baseline-B, NOT Baseline-A.
# Per `ember2024_author_training_patterns.md`: categorical_feature BẮT BUỘC.
LGBM_BASELINE_B: Dict = {
    "objective": "binary",
    "boosting_type": "gbdt",
    "n_estimators": 500,
    "num_leaves": 64,
    "min_data_in_leaf": 100,
    "learning_rate": 0.05,
    "feature_pre_filter": False,
    "verbose": -1,
    "n_jobs": -1,            # Saturate 60-core node (memory `hardware_constraint_cpu_only.md`)
    "device": "cpu",         # NEVER GPU (memory `feedback_ieee_access_node11_only.md`)
}

# Categorical features per EMBER v3 schema + Joyce KDD'25 thrember/model.py
CATEGORICAL_FEATURE_INDICES: List[int] = [2, 3, 4, 5, 6, 701, 702]

# Continual fine-tuning n_estimators per batch (smaller, additive trees)
CONTINUAL_N_ESTIMATORS_PER_BATCH: int = 100

# ── Validation split ─────────────────────────────────────────────────────────
VAL_FRACTION: float = 0.10  # Joyce KDD'25 standard
VAL_STRATIFIED: bool = True

# ── Evaluation ───────────────────────────────────────────────────────────────
# Manuscript: TPR@1%FPR primary; also report TPR@0.1%, ROC-AUC, PR-AUC
TARGET_FPRS: List[float] = [0.001, 0.01]
PRIMARY_METRIC: str = "TPR@1.0%FPR"
PRIMARY_SPLIT: str = "challenge"

# Challenge mixed eval set composition (per manuscript Section 3.2):
# 270K test benign + 4,868 challenge malware
CHALLENGE_BENIGN_N: int = 270_000

# ── Statistical test ─────────────────────────────────────────────────────────
ALPHA: float = 0.05
# With 10 paired samples, min Wilcoxon p = 1/2^9 ≈ 0.002 (one-tailed equivalent).

# ── Prototype budgets ────────────────────────────────────────────────────────
PROTOTYPE_TRAIN_SUBSAMPLE_FRACTION: float = 0.01  # ~23K samples from 2.34M
PROTOTYPE_TEST_SUBSAMPLE_FRACTION: float = 0.05

# ── Figures ──────────────────────────────────────────────────────────────────
FIG_DPI: int = 300
FIG_FONT_FAMILY: str = "serif"

# Manuscript figures (5 PDFs):
#   fig_pipeline.pdf    — experimental pipeline overview
#   fig_temporal.pdf    — window sweep results bar/line chart
#   fig_continual.pdf   — continual learning trajectory
#   fig_trees.pdf       — boosting tree count over batches (continual)
#   fig_unified.pdf     — combined Cohen's d heatmap across all strategies
FIGURE_NAMES: List[str] = [
    "fig_pipeline",
    "fig_temporal",
    "fig_continual",
    "fig_trees",
    "fig_unified",
]

# ── Output layout ────────────────────────────────────────────────────────────
@dataclass
class Paths:
    output_root: str = "results"
    baseline: str = "baseline"
    window_sweep: str = "window_sweep"
    sliding_12w: str = "sliding_12w"
    continual: str = "continual"
    replay: str = "replay"
    decay: str = "decay"
    per_filetype: str = "per_filetype"
    figures: str = "figures"
    tables: str = "tables"

PATHS = Paths()

# ── Phase registry (for main.py CLI) ─────────────────────────────────────────
PHASES: List[str] = [
    "baseline",        # Exp 1: 52w full
    "window_sweep",    # Exp 2: 7 windows × 1 seed
    "sliding_12w",     # Exp 3: 12w sliding position
    "continual",       # Exp 4: warm-start fine-tune
    "replay",          # Exp 5: replay buffer
    "decay",           # Exp 6: temporal decay weighting
    "per_filetype",    # Exp 7: Win32/Win64/.NET breakdown
]
PHASE_ALL: str = "all"
