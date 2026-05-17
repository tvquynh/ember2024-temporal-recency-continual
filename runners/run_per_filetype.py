#!/usr/bin/env python3
"""runners/run_per_filetype.py — Exp 7: Per-file-type breakdown (Win32/Win64/.NET).

Re-run the 12-week vs 52-week baseline comparison restricted to a single file type.
Manuscript Section 4.5: shows that the "less is more" effect varies by file type.

For each file type ∈ {win32, win64, dot_net}:
  - Train on 12-week window data of that file type (the "optimal" window)
  - Compare to 52-week baseline restricted to same file type
  - Evaluate on test + challenge (also restricted to file type)

Outputs per-seed: `results/per_filetype/seed_<S>/metrics.json`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from data_loader import (
    load_train_with_weeks, load_test, load_challenge_mixed,
    apply_window_filter, make_train_val_split,
)
from classifiers import train_baseline_b, predict_proba, compute_metrics
from config import (
    PE_FILE_TYPES, OPTIMAL_WINDOW, VAL_FRACTION, PATHS, RUN_TAG, TRAIN_WEEK_MAX,
)
from runners._common import setup_logging, atomic_write_json, RunLock, seed_status


def run_per_filetype_seed(
    seed: int,
    parquet_dir: str,
    output_root: str = "results",
    prototype: bool = False,
) -> dict:
    seed_dir = Path(output_root) / PATHS.per_filetype / f"seed_{seed:04d}"
    status = seed_status(seed_dir)
    if status == "DONE":
        print(f"[SKIP] seed={seed}: already DONE")
        return {"status": "skipped"}
    if status == "RUNNING":
        print(f"[SKIP] seed={seed}: another run in progress")
        return {"status": "in_progress"}

    file_types = ["win32"] if prototype else PE_FILE_TYPES
    logger = setup_logging(seed_dir, f"per_filetype_seed{seed:04d}")
    logger.info(f"[RUN] Per-filetype seed={seed} file_types={file_types} proto={prototype}")

    with RunLock(seed_dir, info={"phase": "per_filetype", "seed": seed, "tag": RUN_TAG,
                                  "file_types": file_types}) as lock:
        per_filetype = {}
        for ft in file_types:
            logger.info(f"[FT] file_type={ft}")
            # Load all data for this file type only
            X_full, y_full, week_ids, _ = load_train_with_weeks(
                parquet_dir, file_types=[ft], prototype=prototype
            )
            X_test, y_test, _ = load_test(parquet_dir, file_types=[ft], prototype=prototype)
            X_mixed, y_mixed, n_ben, n_ch = load_challenge_mixed(
                parquet_dir, file_types=[ft], prototype=prototype, seed=seed,
            )

            # 52w baseline
            X_tr_52, X_val_52, y_tr_52, y_val_52 = make_train_val_split(
                X_full, y_full, val_fraction=VAL_FRACTION, seed=seed
            )
            model_52 = train_baseline_b(X_tr_52, y_tr_52, X_val_52, y_val_52, seed=seed)

            # 12w optimal window
            X_w, y_w, _ = apply_window_filter(
                X_full, y_full, week_ids,
                window_weeks=OPTIMAL_WINDOW, train_week_max=TRAIN_WEEK_MAX,
            )
            X_tr_w, X_val_w, y_tr_w, y_val_w = make_train_val_split(
                X_w, y_w, val_fraction=VAL_FRACTION, seed=seed
            )
            model_w = train_baseline_b(X_tr_w, y_tr_w, X_val_w, y_val_w, seed=seed)

            per_filetype[ft] = {
                "file_type": ft,
                "n_train_52w": int(len(y_tr_52)),
                "n_train_12w": int(len(y_tr_w)),
                "n_test": int(len(y_test)),
                "n_challenge_benign": int(n_ben),
                "n_challenge_malware": int(n_ch),
                "baseline_52w": {
                    "test": compute_metrics(y_test, predict_proba(model_52, X_test)),
                    "challenge": compute_metrics(y_mixed, predict_proba(model_52, X_mixed)),
                },
                "optimal_12w": {
                    "test": compute_metrics(y_test, predict_proba(model_w, X_test)),
                    "challenge": compute_metrics(y_mixed, predict_proba(model_w, X_mixed)),
                },
            }
            logger.info(
                f"[FT {ft}] 52w chal={per_filetype[ft]['baseline_52w']['challenge']['TPR@1.0%FPR']:.4f} | "
                f"12w chal={per_filetype[ft]['optimal_12w']['challenge']['TPR@1.0%FPR']:.4f}"
            )
            del model_52, model_w, X_full, y_full

        metrics_out = {
            "phase": "per_filetype",
            "seed": seed,
            "file_types": file_types,
            "optimal_window": OPTIMAL_WINDOW,
            "tag": RUN_TAG,
            "per_filetype": per_filetype,
        }
        atomic_write_json(seed_dir / "metrics.json", metrics_out)
        logger.info(f"[DONE] Per-filetype seed={seed}")
        lock.release()
    return {"status": "done", "metrics": metrics_out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--parquet_dir", type=str, required=True)
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true")
    args = ap.parse_args()
    run_per_filetype_seed(args.seed, args.parquet_dir, args.output_root, args.prototype)


if __name__ == "__main__":
    main()
