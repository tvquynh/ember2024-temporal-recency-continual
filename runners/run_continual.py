#!/usr/bin/env python3
"""runners/run_continual.py — Exp 4: Continual fine-tuning via LightGBM `init_model`.

Manuscript Section 5. Pre-train on first 12 weeks; then fine-tune on each subsequent
4-week batch by warm-starting from the previous model. Compare to full retraining
(rebuild from scratch each batch) on the same growing data.

Outputs per-seed: `results/continual/seed_<S>/metrics.json` with per-batch metrics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import (
    load_train_with_weeks, load_test, load_challenge_mixed,
    apply_window_filter, apply_sliding_window, make_train_val_split,
)
from classifiers import (
    train_baseline_b, train_continual_b, predict_proba, compute_metrics,
)
from config import (
    BATCH_WEEKS, N_BATCHES, WARMSTART_INITIAL_WINDOW,
    VAL_FRACTION, PATHS, RUN_TAG, TRAIN_WEEK_MAX,
)
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def run_continual_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    """One seed: pre-train on first 12 weeks, then 10 × 4-week incremental updates.

    Variants in this single runner:
      - "continual": warm-start init_model each batch
      - "retrain":  full retraining on cumulative data each batch (reference)
    """
    seed_dir = Path(output_root) / PATHS.continual / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress")
        return {"status": "in_progress"}

    n_batches = 2 if prototype else N_BATCHES
    logger = setup_logging(seed_dir, f"continual_seed{seed:04d}")
    logger.info(f"[RUN] Continual seed={seed} n_batches={n_batches} proto={prototype}")

    with RunLock(seed_dir, info={"phase": "continual", "seed": seed,
                                 "tag": RUN_TAG, "n_batches": n_batches}) as lock:
        # Load data
        X_full, y_full, week_ids, _ = load_train_with_weeks(parquet_dir, prototype=prototype)
        X_test, y_test, _ = load_test(parquet_dir, prototype=prototype)
        X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
            parquet_dir, prototype=prototype, seed=seed
        )

        # Pre-train on first WARMSTART_INITIAL_WINDOW weeks (e.g., 12 weeks: w0..w11)
        X_init, y_init, _ = apply_sliding_window(
            X_full, y_full, week_ids, start_week=0, size=WARMSTART_INITIAL_WINDOW
        )
        X_tr, X_val, y_tr, y_val = make_train_val_split(
            X_init, y_init, val_fraction=VAL_FRACTION, seed=seed
        )
        logger.info(f"[INIT] Pre-train on weeks 0..{WARMSTART_INITIAL_WINDOW-1}")
        model_continual = train_baseline_b(X_tr, y_tr, X_val, y_val, seed=seed)
        model_retrain = train_baseline_b(X_tr, y_tr, X_val, y_val, seed=seed)
        # Initial eval
        per_batch = []
        per_batch.append({
            "batch": 0,
            "weeks_included": [0, WARMSTART_INITIAL_WINDOW - 1],
            "continual": {
                "test": compute_metrics(y_test, predict_proba(model_continual, X_test)),
                "challenge": compute_metrics(y_mixed, predict_proba(model_continual, X_mixed)),
            },
            "retrain": {
                "test": compute_metrics(y_test, predict_proba(model_retrain, X_test)),
                "challenge": compute_metrics(y_mixed, predict_proba(model_retrain, X_mixed)),
            },
        })

        # Iterate over 4-week batches starting at week WARMSTART_INITIAL_WINDOW
        cumulative_X = [X_init]
        cumulative_y = [y_init]
        for b in range(1, n_batches + 1):
            start_w = WARMSTART_INITIAL_WINDOW + (b - 1) * BATCH_WEEKS
            end_w = min(start_w + BATCH_WEEKS - 1, TRAIN_WEEK_MAX)
            if start_w > TRAIN_WEEK_MAX:
                break

            X_b, y_b, _ = apply_sliding_window(
                X_full, y_full, week_ids, start_week=start_w, size=end_w - start_w + 1
            )
            if len(y_b) == 0:
                logger.warning(f"[BATCH {b}] empty — skip")
                continue

            # Continual: warm-start from previous model
            X_b_tr, _, y_b_tr, _ = make_train_val_split(
                X_b, y_b, val_fraction=VAL_FRACTION, seed=seed + b
            )
            model_continual = train_continual_b(
                X_b_tr, y_b_tr, init_model=model_continual, seed=seed + b,
            )

            # Retrain: rebuild on cumulative data
            cumulative_X.append(X_b)
            cumulative_y.append(y_b)
            X_cum = np.vstack(cumulative_X)
            y_cum = np.concatenate(cumulative_y)
            X_cum_tr, X_cum_val, y_cum_tr, y_cum_val = make_train_val_split(
                X_cum, y_cum, val_fraction=VAL_FRACTION, seed=seed
            )
            model_retrain = train_baseline_b(
                X_cum_tr, y_cum_tr, X_cum_val, y_cum_val, seed=seed,
            )

            # Eval both
            entry = {
                "batch": b,
                "weeks_included": [start_w, end_w],
                "n_batch": int(len(y_b)),
                "n_cumulative": int(len(y_cum)),
                "continual": {
                    "test": compute_metrics(y_test, predict_proba(model_continual, X_test)),
                    "challenge": compute_metrics(y_mixed, predict_proba(model_continual, X_mixed)),
                },
                "retrain": {
                    "test": compute_metrics(y_test, predict_proba(model_retrain, X_test)),
                    "challenge": compute_metrics(y_mixed, predict_proba(model_retrain, X_mixed)),
                },
            }
            per_batch.append(entry)
            logger.info(
                f"[BATCH {b}] w{start_w}-{end_w}: "
                f"continual chal TPR@1%={entry['continual']['challenge']['TPR@1.0%FPR']:.4f} | "
                f"retrain chal TPR@1%={entry['retrain']['challenge']['TPR@1.0%FPR']:.4f}"
            )

        metrics_out = {
            "phase": "continual",
            "seed": seed,
            "warmstart_initial_window": WARMSTART_INITIAL_WINDOW,
            "batch_weeks": BATCH_WEEKS,
            "n_batches_run": len(per_batch) - 1,
            "n_challenge_benign": int(n_ben),
            "n_challenge_malware": int(n_ch),
            "tag": RUN_TAG,
            "per_batch": per_batch,
        }
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Continual seed={seed}")
        lock.release()

    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_continual_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
