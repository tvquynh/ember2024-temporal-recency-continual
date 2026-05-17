#!/usr/bin/env python3
"""runners/run_window_sweep.py — Exp 2: Window sweep w ∈ {4,8,12,16,24,36,52} × 1 seed.

Manuscript Table 4. Each window trains a fresh Baseline-B on the last `w` weeks.

Outputs per-seed: `results/window_sweep/seed_<S>/metrics.json` with per-window metrics.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import (
    load_train_with_weeks, load_test, load_challenge_mixed,
    apply_window_filter, make_train_val_split,
)
from classifiers import train_baseline_b, predict_proba, compute_metrics
from config import (
    WINDOW_SIZES, PROTOTYPE_WINDOW_SIZES, VAL_FRACTION, PATHS, RUN_TAG,
    TRAIN_WEEK_MAX,
)
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def run_window_sweep_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    """Sweep 7 (or 2 in prototype) windows for one seed."""
    seed_dir = Path(output_root) / PATHS.window_sweep / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress")
        return {"status": "in_progress"}

    windows = PROTOTYPE_WINDOW_SIZES if prototype else WINDOW_SIZES
    logger = setup_logging(seed_dir, f"window_sweep_seed{seed:04d}")
    logger.info(f"[RUN] Window sweep seed={seed} windows={windows} proto={prototype}")

    with RunLock(seed_dir, info={"phase": "window_sweep", "seed": seed,
                                 "windows": windows, "tag": RUN_TAG}) as lock:
        # Load once, filter many times
        X_full, y_full, week_ids, _ = load_train_with_weeks(parquet_dir, prototype=prototype)
        X_test, y_test, _ = load_test(parquet_dir, prototype=prototype)
        X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
            parquet_dir, prototype=prototype, seed=seed
        )

        per_window = {}
        for w in windows:
            X_w, y_w, _ = apply_window_filter(
                X_full, y_full, week_ids, window_weeks=w, train_week_max=TRAIN_WEEK_MAX
            )
            X_tr, X_val, y_tr, y_val = make_train_val_split(
                X_w, y_w, val_fraction=VAL_FRACTION, seed=seed
            )
            model = train_baseline_b(X_tr, y_tr, X_val, y_val, seed=seed)
            y_score_test = predict_proba(model, X_test)
            y_score_mixed = predict_proba(model, X_mixed)
            per_window[str(w)] = {
                "window_weeks": w,
                "n_train": int(len(y_tr)),
                "n_val": int(len(y_val)),
                "test": compute_metrics(y_test, y_score_test),
                "challenge": compute_metrics(y_mixed, y_score_mixed),
            }
            logger.info(
                f"[WINDOW] w={w}: test TPR@1%={per_window[str(w)]['test']['TPR@1.0%FPR']:.4f} | "
                f"chal TPR@1%={per_window[str(w)]['challenge']['TPR@1.0%FPR']:.4f}"
            )
            del model, X_w, y_w  # free memory

        metrics_out = {
            "phase": "window_sweep",
            "seed": seed,
            "windows": windows,
            "n_challenge_benign": int(n_ben),
            "n_challenge_malware": int(n_ch),
            "tag": RUN_TAG,
            "per_window": per_window,
        }
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Window sweep seed={seed}")
        lock.release()

    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_window_sweep_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
