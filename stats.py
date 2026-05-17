#!/usr/bin/env python3
"""stats.py — Wilcoxon signed-rank + Cohen's d + 95% CI for paired comparisons.

Per manuscript Section 3.4:
- 10 paired samples (seeds) → min Wilcoxon p ≈ 0.002
- Cohen's d > 0.8 = large effect
- Two-sided test, alpha=0.05
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats as sp_stats

logger = logging.getLogger(__name__)


def cohens_d_paired(baseline: List[float], proposed: List[float]) -> float:
    """Cohen's d for paired samples: d = mean(diff) / std(diff).

    Per manuscript Eq. (1).
    """
    diff = np.asarray(proposed) - np.asarray(baseline)
    if len(diff) < 2 or np.std(diff, ddof=1) == 0:
        return 0.0
    return float(np.mean(diff) / np.std(diff, ddof=1))


def wilcoxon_paired(
    baseline: List[float],
    proposed: List[float],
    alternative: str = "two-sided",
) -> Tuple[float, float, bool]:
    """Wilcoxon signed-rank test.

    Returns (W, p, significant_at_0.05).
    """
    diff = np.asarray(proposed) - np.asarray(baseline)
    if len(diff) < 2 or np.all(diff == 0):
        return 0.0, 1.0, False
    res = sp_stats.wilcoxon(diff, alternative=alternative)
    return float(res.statistic), float(res.pvalue), bool(res.pvalue < 0.05)


def ci_95(values: List[float]) -> Tuple[float, float]:
    """Approximate 95% CI via t-distribution (n-1 df)."""
    arr = np.asarray(values)
    n = len(arr)
    if n < 2:
        return float(arr[0]) if n == 1 else 0.0, float(arr[0]) if n == 1 else 0.0
    mean = float(np.mean(arr))
    sem = float(np.std(arr, ddof=1) / np.sqrt(n))
    t_crit = sp_stats.t.ppf(0.975, n - 1)
    return mean - t_crit * sem, mean + t_crit * sem


def compare_pair(
    baseline: List[float],
    proposed: List[float],
    metric_name: str = "TPR@1.0%FPR",
) -> Dict:
    """Full paired comparison: mean ± std, Δpp, Wilcoxon, Cohen's d, 95% CI.

    Output JSON-serializable dict.
    """
    base_arr = np.asarray(baseline)
    prop_arr = np.asarray(proposed)
    delta = prop_arr - base_arr

    w_stat, p_value, sig = wilcoxon_paired(baseline, proposed)
    d = cohens_d_paired(baseline, proposed)
    base_lo, base_hi = ci_95(baseline)
    prop_lo, prop_hi = ci_95(proposed)

    return {
        "metric": metric_name,
        "n_seeds": int(len(base_arr)),
        "baseline_mean": float(np.mean(base_arr)),
        "baseline_std": float(np.std(base_arr, ddof=1)) if len(base_arr) > 1 else 0.0,
        "baseline_ci95": [float(base_lo), float(base_hi)],
        "proposed_mean": float(np.mean(prop_arr)),
        "proposed_std": float(np.std(prop_arr, ddof=1)) if len(prop_arr) > 1 else 0.0,
        "proposed_ci95": [float(prop_lo), float(prop_hi)],
        "delta_pp": float(np.mean(delta) * 100),  # percentage points
        "delta_mean": float(np.mean(delta)),
        "delta_std": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
        "wilcoxon_stat": w_stat,
        "wilcoxon_p": p_value,
        "cohens_d": d,
        "significant": sig,
    }
