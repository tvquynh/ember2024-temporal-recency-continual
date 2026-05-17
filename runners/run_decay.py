#!/usr/bin/env python3
"""runners/run_decay.py — Exp 6: Temporal decay sample weighting.

Apply exponentially decaying sample weights based on week age. Half-lives tested:
hl ∈ {4, 8, 12, 26} weeks. Weight for a sample at week w (w_max = 51):
    weight(w) = 0.5 ** ((w_max - w) / hl)

Older samples get downweighted exponentially. Train ONE LightGBM per half-life on
the full 52-week corpus with weighted samples.

Manuscript Section 5.3.

Outputs per-seed: `results/decay/seed_<S>/metrics.json` per half-life.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import lightgbm as lgb

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import (
    load_train_with_weeks, load_test, load_challenge_mixed, make_train_val_split,
)
from classifiers import predict_proba, compute_metrics
from config import (
    DECAY_HALF_LIVES, LGBM_BASELINE_B, CATEGORICAL_FEATURE_INDICES,
    VAL_FRACTION, PATHS, RUN_TAG, TRAIN_WEEK_MAX,
)
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def compute_decay_weights(week_ids: np.ndarray, half_life: int,
                          train_week_max: int = TRAIN_WEEK_MAX) -> np.ndarray:
    """exp decay: weight(w) = 0.5 ** ((w_max - w) / half_life). Newer = higher."""
    age = train_week_max - week_ids  # 0 for newest, train_week_max for oldest
    return np.power(0.5, age / half_life).astype(np.float32)


def train_decay_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    sample_weight: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    sample_weight_val: np.ndarray,
    seed: int,
) -> lgb.LGBMClassifier:
    params = dict(LGBM_BASELINE_B)
    params["random_state"] = seed
    params["seed"] = seed
    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_tr, y_tr,
        sample_weight=sample_weight,
        eval_set=[(X_val, y_val)],
        eval_sample_weight=[sample_weight_val],
        categorical_feature=CATEGORICAL_FEATURE_INDICES,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )
    return model


def run_decay_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    seed_dir = Path(output_root) / PATHS.decay / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress")
        return {"status": "in_progress"}

    half_lives = [12] if prototype else DECAY_HALF_LIVES
    logger = setup_logging(seed_dir, f"decay_seed{seed:04d}")
    logger.info(f"[RUN] Decay seed={seed} half_lives={half_lives} proto={prototype}")

    with RunLock(seed_dir, info={"phase": "decay", "seed": seed, "tag": RUN_TAG,
                                  "half_lives": half_lives}) as lock:
        X_full, y_full, week_ids, _ = load_train_with_weeks(parquet_dir, prototype=prototype)
        X_test, y_test, _ = load_test(parquet_dir, prototype=prototype)
        X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
            parquet_dir, prototype=prototype, seed=seed
        )

        per_hl = {}
        # Stratified train/val split (preserve week_ids for weight computation)
        from sklearn.model_selection import train_test_split
        idx_all = np.arange(len(y_full))
        idx_tr, idx_val = train_test_split(
            idx_all, test_size=VAL_FRACTION, stratify=y_full, random_state=seed
        )
        X_tr_all = X_full[idx_tr]
        y_tr_all = y_full[idx_tr]
        wk_tr = week_ids[idx_tr]
        X_val_all = X_full[idx_val]
        y_val_all = y_full[idx_val]
        wk_val = week_ids[idx_val]

        for hl in half_lives:
            logger.info(f"[HL] half_life={hl} weeks")
            sw_tr = compute_decay_weights(wk_tr, half_life=hl)
            sw_val = compute_decay_weights(wk_val, half_life=hl)
            model = train_decay_baseline(
                X_tr_all, y_tr_all, sw_tr,
                X_val_all, y_val_all, sw_val,
                seed=seed,
            )
            per_hl[str(hl)] = {
                "half_life_weeks": hl,
                "weight_oldest": float(sw_tr.min()),
                "weight_newest": float(sw_tr.max()),
                "n_train": int(len(y_tr_all)),
                "test": compute_metrics(y_test, predict_proba(model, X_test)),
                "challenge": compute_metrics(y_mixed, predict_proba(model, X_mixed)),
            }
            logger.info(
                f"[HL {hl}] chal TPR@1%={per_hl[str(hl)]['challenge']['TPR@1.0%FPR']:.4f}"
            )
            del model

        metrics_out = {
            "phase": "decay",
            "seed": seed,
            "half_lives": half_lives,
            "n_challenge_benign": int(n_ben),
            "n_challenge_malware": int(n_ch),
            "tag": RUN_TAG,
            "per_half_life": per_hl,
        }
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Decay seed={seed}")
        lock.release()
    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_decay_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
