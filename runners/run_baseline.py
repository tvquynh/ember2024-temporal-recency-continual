#!/usr/bin/env python3
"""runners/run_baseline.py — Exp 1: 52-week full baseline (Baseline-B Joyce KDD'25).

Single seed. Outputs `results/baseline/seed_<S>/metrics.json` with test + challenge metrics.

Called from main.py:
    python main.py --phase baseline --seed 42 --parquet_dir /home/apps/parquet_clean-week

Manuscript reference: Table 4 row "52w (full)" baseline value 56.11% ± 1.50% TPR@1%FPR challenge.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow importing top-level F11 modules when run as script
sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import load_train_with_weeks, load_test, load_challenge_mixed, make_train_val_split
from classifiers import train_baseline_b, predict_proba, compute_metrics
from config import VAL_FRACTION, PATHS, RUN_TAG
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def run_baseline_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    """Train Baseline-B on full 52-week corpus for one seed."""
    seed_dir = Path(output_root) / PATHS.baseline / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress (RUNNING.lock exists)")
        return {"status": "in_progress"}

    logger = setup_logging(seed_dir, f"baseline_seed{seed:04d}")
    logger.info(f"[RUN] Baseline seed={seed}, prototype={prototype}, tag={RUN_TAG}")

    with RunLock(seed_dir, info={"phase": "baseline", "seed": seed, "tag": RUN_TAG}) as lock:
        # Load data
        X_train, y_train, week_ids, _ = load_train_with_weeks(parquet_dir, prototype=prototype)
        X_test, y_test, _ = load_test(parquet_dir, prototype=prototype)
        X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
            parquet_dir, prototype=prototype, seed=seed
        )

        # 90/10 stratified val split
        X_tr, X_val, y_tr, y_val = make_train_val_split(
            X_train, y_train, val_fraction=VAL_FRACTION, seed=seed
        )

        # Train
        model = train_baseline_b(X_tr, y_tr, X_val, y_val, seed=seed)

        # Evaluate
        y_score_test = predict_proba(model, X_test)
        y_score_mixed = predict_proba(model, X_mixed)
        test_metrics = compute_metrics(y_test, y_score_test)
        chal_metrics = compute_metrics(y_mixed, y_score_mixed)

        metrics_out = {
            "phase": "baseline",
            "seed": seed,
            "window_weeks": 52,
            "n_train": int(len(y_tr)),
            "n_val": int(len(y_val)),
            "n_test": int(len(y_test)),
            "n_challenge_benign": int(n_ben),
            "n_challenge_malware": int(n_ch),
            "tag": RUN_TAG,
            "test": test_metrics,
            "challenge": chal_metrics,
        }
        # Write metrics.json atomically BEFORE releasing lock
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Baseline seed={seed}: test TPR@1%={test_metrics['TPR@1.0%FPR']:.4f}, "
                    f"chal TPR@1%={chal_metrics['TPR@1.0%FPR']:.4f}")
        lock.release()

    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_baseline_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
