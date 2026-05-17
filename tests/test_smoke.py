#!/usr/bin/env python3
"""tests/test_smoke.py — fast pytest checks (<2 min, no parquet data).

Verifies:
- SEEDS match project standard
- Baseline-B params match Joyce KDD'25 reference
- CATEGORICAL_FEATURES match thrember/model.py
- compute_metrics returns correct keys
- Wilcoxon + Cohen's d produce expected values on synthetic data
- LightGBM warm-start (init_model) actually appends trees
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from classifiers import (
    train_baseline_b, train_continual_b, predict_proba, compute_metrics,
)
from stats import cohens_d_paired, wilcoxon_paired, compare_pair


# ── Constants conformance ───────────────────────────────────────────────────
def test_seeds_match_project_standard():
    """Per memory `project_seeds_convention.md`."""
    expected = [42, 123, 456, 789, 1011, 2026, 3141, 4242, 5555, 6789]
    assert config.SEEDS == expected, f"SEEDS={config.SEEDS} != {expected}"
    assert config.PROTOTYPE_SEEDS == [42, 123]


def test_baseline_b_params_match_joyce_kdd25():
    """Reference: github.com/joyce/ember2024 lgbm_config.json (per memory)."""
    p = config.LGBM_BASELINE_B
    assert p["n_estimators"] == 500
    assert p["num_leaves"] == 64
    assert p["min_data_in_leaf"] == 100
    assert p["learning_rate"] == 0.05
    assert p["objective"] == "binary"
    assert p["boosting_type"] == "gbdt"
    assert p["feature_pre_filter"] is False


def test_baseline_b_is_cpu_only():
    """Per memory `feedback_ieee_access_node11_only.md`."""
    assert config.LGBM_BASELINE_B["device"] == "cpu"


def test_baseline_b_uses_all_cores():
    """Per memory `hardware_constraint_cpu_only.md`."""
    assert config.LGBM_BASELINE_B["n_jobs"] == -1


def test_categorical_features_match_thrember():
    """Per Joyce KDD'25 thrember/model.py."""
    assert config.CATEGORICAL_FEATURE_INDICES == [2, 3, 4, 5, 6, 701, 702]


def test_window_sizes_cover_manuscript():
    """Manuscript Table 4 lists [8,12,16,24,36,52]; we also include 4 for completeness."""
    for w in [8, 12, 16, 24, 36, 52]:
        assert w in config.WINDOW_SIZES, f"Missing manuscript window {w}"


def test_optimal_window_is_12():
    """Manuscript main finding."""
    assert config.OPTIMAL_WINDOW == 12


# ── Stats correctness ───────────────────────────────────────────────────────
def test_cohens_d_zero_when_identical():
    base = [0.5] * 10
    prop = [0.5] * 10
    assert cohens_d_paired(base, prop) == 0.0


def test_cohens_d_positive_when_proposed_better():
    rng = np.random.RandomState(42)
    base = rng.normal(0.5, 0.01, 10).tolist()
    # Add small noise to proposed so diff has variance (real-world experiments always have noise)
    prop = (np.array(base) + 0.1 + rng.normal(0, 0.005, 10)).tolist()
    d = cohens_d_paired(base, prop)
    assert d > 2.0, f"Expected large d, got {d}"


def test_wilcoxon_min_p_with_10_seeds():
    """With 10 paired samples all favoring same direction, min p = 1/2^9 ≈ 0.002."""
    base = [0.5] * 10
    prop = [0.6, 0.61, 0.59, 0.62, 0.58, 0.6, 0.63, 0.59, 0.6, 0.61]
    _, p, sig = wilcoxon_paired(base, prop)
    assert sig
    assert p <= 0.005, f"Expected p ≈ 0.002, got {p}"


def test_compare_pair_output_schema():
    base = [0.5] * 10
    prop = [0.6] * 10
    res = compare_pair(base, prop)
    for key in [
        "metric", "n_seeds", "baseline_mean", "baseline_std", "baseline_ci95",
        "proposed_mean", "proposed_std", "proposed_ci95",
        "delta_pp", "wilcoxon_p", "cohens_d", "significant",
    ]:
        assert key in res, f"Missing key: {key}"


# ── compute_metrics ─────────────────────────────────────────────────────────
def test_compute_metrics_returns_required_keys():
    rng = np.random.RandomState(42)
    y_true = rng.randint(0, 2, 1000)
    y_score = rng.uniform(0, 1, 1000)
    m = compute_metrics(y_true, y_score)
    for k in ["ROC-AUC", "PR-AUC", "TPR@0.1%FPR", "TPR@1.0%FPR"]:
        assert k in m, f"Missing metric {k}"
        assert 0.0 <= m[k] <= 1.0


def test_compute_metrics_perfect_classifier():
    y_true = np.array([0]*100 + [1]*100)
    y_score = np.array([0.1]*100 + [0.9]*100)
    m = compute_metrics(y_true, y_score)
    assert m["ROC-AUC"] >= 0.99
    assert m["TPR@1.0%FPR"] >= 0.99


# ── LightGBM warm-start ─────────────────────────────────────────────────────
def test_continual_warmstart_appends_trees():
    """Verify init_model API actually adds trees on top of an existing model."""
    rng = np.random.RandomState(42)
    n_features = 50
    n_samples = 500
    X1 = rng.rand(n_samples, n_features).astype(np.float32)
    y1 = rng.randint(0, 2, n_samples)
    X2 = rng.rand(n_samples, n_features).astype(np.float32)
    y2 = rng.randint(0, 2, n_samples)

    # Override CATEGORICAL_FEATURE_INDICES temporarily to avoid index out of range
    import config as cfg
    saved = cfg.CATEGORICAL_FEATURE_INDICES
    cfg.CATEGORICAL_FEATURE_INDICES = []
    try:
        model_init = train_baseline_b(X1, y1, seed=42, n_estimators=20)
        n_trees_init = model_init.booster_.num_trees()
        assert n_trees_init >= 1

        booster_warm = train_continual_b(X2, y2, init_model=model_init, seed=42,
                                          n_estimators_per_batch=10)
        n_trees_after = booster_warm.num_trees()
        assert n_trees_after == n_trees_init + 10, \
            f"Expected {n_trees_init + 10} trees, got {n_trees_after}"
        # Verify predict_proba works on Booster
        probs = predict_proba(booster_warm, X2)
        assert probs.shape == (X2.shape[0],), f"Expected shape ({X2.shape[0]},), got {probs.shape}"
        assert np.all((0 <= probs) & (probs <= 1)), "probabilities out of [0,1]"
    finally:
        cfg.CATEGORICAL_FEATURE_INDICES = saved


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
