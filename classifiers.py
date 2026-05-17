#!/usr/bin/env python3
"""classifiers.py — LightGBM Baseline-B wrapper for F11.

Per project memory:
- `feedback_baseline_only_B.md`: ONLY Baseline-B (Joyce KDD'25 lgbm_config.json).
- `feedback_ieee_access_node11_only.md`: CPU only — LightGBM GPU CUDA wheel broken.
- `ember2024_author_training_patterns.md`: categorical_feature is REQUIRED, val 10% stratified.
- `hardware_constraint_cpu_only.md`: BẮT BUỘC n_jobs=-1.

Provides:
- `train_baseline_b(X_tr, y_tr, X_val, y_val, seed, params=None)` — fit from scratch
- `train_continual_b(X_tr, y_tr, init_model, n_estimators, seed)` — warm-start fine-tune
- `predict_proba(model, X)` — uniform API
- `compute_metrics(y_true, y_score)` — ROC-AUC, PR-AUC, TPR@{0.1, 1}%FPR
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from config import (
    LGBM_BASELINE_B,
    CATEGORICAL_FEATURE_INDICES,
    CONTINUAL_N_ESTIMATORS_PER_BATCH,
    TARGET_FPRS,
)

logger = logging.getLogger(__name__)


def _make_params(seed: int, n_estimators: Optional[int] = None) -> Dict:
    """Build LightGBM params with seed + optional override of n_estimators."""
    params = dict(LGBM_BASELINE_B)
    params["random_state"] = seed
    params["seed"] = seed       # LightGBM internal seed
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    return params


def train_baseline_b(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    seed: int = 42,
    n_estimators: Optional[int] = None,
) -> lgb.LGBMClassifier:
    """Fit Baseline-B LightGBM from scratch.

    `categorical_feature` is passed via fit() per LightGBM 4.6 API.
    """
    params = _make_params(seed, n_estimators)
    model = lgb.LGBMClassifier(**params)

    fit_kwargs = {
        "categorical_feature": CATEGORICAL_FEATURE_INDICES,
    }
    if X_val is not None and y_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["callbacks"] = [lgb.early_stopping(stopping_rounds=50, verbose=False)]

    model.fit(X_tr, y_tr, **fit_kwargs)
    logger.info(
        f"[TRAIN] Baseline-B seed={seed}: "
        f"n_train={len(y_tr):,} mal_ratio={y_tr.mean():.3f} "
        f"n_estimators={model.n_estimators_ if hasattr(model, 'n_estimators_') else params['n_estimators']}"
    )
    return model


def train_continual_b(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    init_model,
    seed: int,
    n_estimators_per_batch: int = CONTINUAL_N_ESTIMATORS_PER_BATCH,
):
    """Warm-start continual fine-tuning via `init_model`.

    Adds `n_estimators_per_batch` additional trees on top of `init_model`.
    Per LightGBM docs: trees are appended (additive refinement on residuals).

    Returns a `lgb.Booster` (not sklearn LGBMClassifier) — wrapping the booster
    in the sklearn class without going through .fit() leaves internal state
    incomplete and breaks .predict_proba(). `predict_proba()` helper handles both
    types via duck-typing.
    """
    # Accept either LGBMClassifier or Booster as init
    if isinstance(init_model, lgb.LGBMClassifier):
        booster_init = init_model.booster_
    elif isinstance(init_model, lgb.Booster):
        booster_init = init_model
    else:
        raise TypeError(f"init_model must be LGBMClassifier or Booster, got {type(init_model)}")

    params = dict(LGBM_BASELINE_B)
    params["seed"] = seed
    # Remove sklearn-style keys not used by lgb.train()
    for k in ("n_estimators", "random_state"):
        params.pop(k, None)

    train_data = lgb.Dataset(
        X_tr,
        label=y_tr,
        categorical_feature=CATEGORICAL_FEATURE_INDICES,
        free_raw_data=False,
    )
    booster_new = lgb.train(
        params,
        train_data,
        num_boost_round=n_estimators_per_batch,
        init_model=booster_init,
    )
    n_total = booster_new.num_trees()
    logger.info(
        f"[TRAIN] Continual fine-tune seed={seed}: "
        f"init_trees={booster_init.num_trees()} +{n_estimators_per_batch} → total {n_total}"
    )
    return booster_new


def predict_proba(model, X: np.ndarray) -> np.ndarray:
    """Uniform predict_proba returning P(class=1).

    Accepts either:
      - lgb.LGBMClassifier (from train_baseline_b) → uses .predict_proba()
      - lgb.Booster (from train_continual_b) → uses .predict() which returns probabilities for binary
    """
    if isinstance(model, lgb.Booster):
        return model.predict(X)
    return model.predict_proba(X)[:, 1]


def compute_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    """Standard metrics: ROC-AUC, PR-AUC, TPR@{0.1%, 1%}FPR.

    Manuscript primary metric: TPR@1%FPR (challenge split).
    """
    results = {
        "ROC-AUC": float(roc_auc_score(y_true, y_score)),
        "PR-AUC": float(average_precision_score(y_true, y_score)),
    }
    fpr, tpr, _ = roc_curve(y_true, y_score)
    for target_fpr in TARGET_FPRS:
        # Find largest TPR with FPR <= target_fpr
        idx = np.searchsorted(fpr, target_fpr, side="right") - 1
        idx = max(0, min(idx, len(tpr) - 1))
        key = f"TPR@{target_fpr*100:.1f}%FPR"
        results[key] = float(tpr[idx])
    return results
