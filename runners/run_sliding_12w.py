#!/usr/bin/env python3
"""runners/run_sliding_12w.py — Exp 3: 12-week sliding-window position scan.

Train a baseline-B LightGBM on each 12-week slice [start_week, start_week+12)
for start_week ∈ {0, 1, ..., 40}. Shows that recent positions (e.g., w40-51)
strongly outperform older positions (e.g., w00-11) on the challenge set.

Manuscript Section 4.3.

Outputs per-seed: `results/sliding_12w/seed_<S>/metrics.json` with per-position metrics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import (
    load_train_with_weeks, load_test, load_challenge_mixed,
    apply_sliding_window, make_train_val_split,
)
from classifiers import train_baseline_b, predict_proba, compute_metrics
from config import (
    SLIDING_WINDOW_SIZE, SLIDING_START_WEEKS,
    VAL_FRACTION, PATHS, RUN_TAG,
)
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def run_sliding_12w_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    seed_dir = Path(output_root) / PATHS.sliding_12w / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress")
        return {"status": "in_progress"}

    # Prototype: only test 3 positions (start, middle, end)
    start_weeks = [0, 20, 40] if prototype else SLIDING_START_WEEKS

    logger = setup_logging(seed_dir, f"sliding_12w_seed{seed:04d}")
    logger.info(f"[RUN] Sliding 12w seed={seed} positions={start_weeks} proto={prototype}")

    with RunLock(seed_dir, info={"phase": "sliding_12w", "seed": seed,
                                  "n_positions": len(start_weeks), "tag": RUN_TAG}) as lock:
        X_full, y_full, week_ids, _ = load_train_with_weeks(parquet_dir, prototype=prototype)
        X_test, y_test, _ = load_test(parquet_dir, prototype=prototype)
        X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
            parquet_dir, prototype=prototype, seed=seed
        )

        per_position = {}
        for start_w in start_weeks:
            X_pos, y_pos, _ = apply_sliding_window(
                X_full, y_full, week_ids, start_week=start_w, size=SLIDING_WINDOW_SIZE
            )
            if len(y_pos) == 0:
                logger.warning(f"[POSITION] w{start_w:02d}: empty, skip")
                continue
            X_tr, X_val, y_tr, y_val = make_train_val_split(
                X_pos, y_pos, val_fraction=VAL_FRACTION, seed=seed
            )
            model = train_baseline_b(X_tr, y_tr, X_val, y_val, seed=seed)
            y_score_test = predict_proba(model, X_test)
            y_score_mixed = predict_proba(model, X_mixed)
            key = f"w{start_w:02d}-{start_w + SLIDING_WINDOW_SIZE - 1:02d}"
            per_position[key] = {
                "start_week": start_w,
                "end_week": start_w + SLIDING_WINDOW_SIZE - 1,
                "n_train": int(len(y_tr)),
                "test": compute_metrics(y_test, y_score_test),
                "challenge": compute_metrics(y_mixed, y_score_mixed),
            }
            logger.info(
                f"[POSITION] {key}: chal TPR@1%={per_position[key]['challenge']['TPR@1.0%FPR']:.4f}"
            )
            del model

        metrics_out = {
            "phase": "sliding_12w",
            "seed": seed,
            "window_size": SLIDING_WINDOW_SIZE,
            "n_positions": len(per_position),
            "n_challenge_benign": int(n_ben),
            "n_challenge_malware": int(n_ch),
            "tag": RUN_TAG,
            "per_position": per_position,
        }
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Sliding 12w seed={seed}")
        lock.release()
    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_sliding_12w_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
