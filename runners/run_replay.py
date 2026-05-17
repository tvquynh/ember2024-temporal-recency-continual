#!/usr/bin/env python3
"""runners/run_replay.py — Exp 5: Replay buffer continual learning.

Like run_continual but retains a fraction `r ∈ {5%, 10%, 20%, 50%}` of older data
when fine-tuning on each new batch. Pre-train on first 12 weeks; each subsequent
4-week batch trains on new_batch ∪ replay_buffer where replay_buffer is sampled
from cumulative older data at fraction r.

Manuscript Section 5.2. Replay tends to underperform pure continual fine-tuning
but is included as a reference strategy.

Outputs per-seed: `results/replay/seed_<S>/metrics.json` (per fraction × per batch).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import (
    load_train_with_weeks, load_test, load_challenge_mixed,
    apply_sliding_window, make_train_val_split,
)
from classifiers import train_baseline_b, predict_proba, compute_metrics
from config import (
    BATCH_WEEKS, N_BATCHES, WARMSTART_INITIAL_WINDOW, REPLAY_FRACTIONS,
    VAL_FRACTION, PATHS, RUN_TAG, TRAIN_WEEK_MAX,
)
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def run_replay_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    seed_dir = Path(output_root) / PATHS.replay / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress")
        return {"status": "in_progress"}

    fractions = [0.10] if prototype else REPLAY_FRACTIONS
    n_batches = 2 if prototype else N_BATCHES
    logger = setup_logging(seed_dir, f"replay_seed{seed:04d}")
    logger.info(f"[RUN] Replay seed={seed} fractions={fractions} n_batches={n_batches}")

    with RunLock(seed_dir, info={"phase": "replay", "seed": seed, "tag": RUN_TAG,
                                  "fractions": fractions}) as lock:
        X_full, y_full, week_ids, _ = load_train_with_weeks(parquet_dir, prototype=prototype)
        X_test, y_test, _ = load_test(parquet_dir, prototype=prototype)
        X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
            parquet_dir, prototype=prototype, seed=seed
        )

        results_by_fraction = {}
        rng = np.random.RandomState(seed)

        for frac in fractions:
            logger.info(f"[FRAC] replay_fraction={frac:.2%}")
            # Pre-train on initial 12 weeks
            X_init, y_init, _ = apply_sliding_window(
                X_full, y_full, week_ids, start_week=0, size=WARMSTART_INITIAL_WINDOW
            )
            X_tr, X_val, y_tr, y_val = make_train_val_split(
                X_init, y_init, val_fraction=VAL_FRACTION, seed=seed
            )
            model = train_baseline_b(X_tr, y_tr, X_val, y_val, seed=seed)

            per_batch = [{
                "batch": 0,
                "weeks_included": [0, WARMSTART_INITIAL_WINDOW - 1],
                "test": compute_metrics(y_test, predict_proba(model, X_test)),
                "challenge": compute_metrics(y_mixed, predict_proba(model, X_mixed)),
            }]
            # Replay buffer = cumulative older data (initial weeks)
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
                    continue

                # Build replay buffer: sample `frac` from cumulative older data
                X_old = np.vstack(cumulative_X)
                y_old = np.concatenate(cumulative_y)
                n_replay = int(len(y_old) * frac)
                if n_replay > 0:
                    idx_replay = rng.choice(len(y_old), n_replay, replace=False)
                    X_replay = X_old[idx_replay]
                    y_replay = y_old[idx_replay]
                else:
                    X_replay = np.empty((0, X_b.shape[1]), dtype=X_b.dtype)
                    y_replay = np.empty(0, dtype=y_b.dtype)

                # Train on new batch + replay buffer (retrain from scratch each batch)
                X_combo = np.vstack([X_b, X_replay])
                y_combo = np.concatenate([y_b, y_replay])
                X_c_tr, X_c_val, y_c_tr, y_c_val = make_train_val_split(
                    X_combo, y_combo, val_fraction=VAL_FRACTION, seed=seed
                )
                model = train_baseline_b(X_c_tr, y_c_tr, X_c_val, y_c_val, seed=seed)

                # Eval
                entry = {
                    "batch": b,
                    "weeks_included": [start_w, end_w],
                    "n_batch": int(len(y_b)),
                    "n_replay": int(len(y_replay)),
                    "n_combo": int(len(y_combo)),
                    "test": compute_metrics(y_test, predict_proba(model, X_test)),
                    "challenge": compute_metrics(y_mixed, predict_proba(model, X_mixed)),
                }
                per_batch.append(entry)
                logger.info(
                    f"[FRAC {frac:.2%} BATCH {b}] chal TPR@1%={entry['challenge']['TPR@1.0%FPR']:.4f}"
                )

                cumulative_X.append(X_b)
                cumulative_y.append(y_b)
                del model, X_combo, y_combo

            results_by_fraction[f"{frac:.2f}"] = {
                "fraction": frac,
                "per_batch": per_batch,
            }

        metrics_out = {
            "phase": "replay",
            "seed": seed,
            "fractions": fractions,
            "n_batches_target": n_batches,
            "n_challenge_benign": int(n_ben),
            "n_challenge_malware": int(n_ch),
            "tag": RUN_TAG,
            "by_fraction": results_by_fraction,
        }
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Replay seed={seed}")
        lock.release()
    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_replay_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
