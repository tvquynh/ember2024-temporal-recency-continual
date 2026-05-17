#!/usr/bin/env python3
"""main.py — F11 entry point.

Usage:
    # Smoke test (fast, ~30 min on node11)
    python main.py --prototype --seed 42 --phase baseline

    # Single seed, single phase (full)
    python main.py --seed 42 --phase window_sweep \\
        --parquet_dir /home/apps/parquet_clean-week

    # Single seed, all phases (full pipeline ~6h on node11)
    python main.py --seed 42 --phase all

    # Resume: skip seeds with metrics.json already present
    python main.py --seed 42 --phase all --resume

Phases (defined in config.PHASES):
    baseline       — Exp 1: 52w full baseline (Joyce KDD'25 Baseline-B)
    window_sweep   — Exp 2: 7 windows × 1 seed (Table 4)
    sliding_12w    — Exp 3: 12w sliding position (TBD Phase 1B)
    continual      — Exp 4: warm-start fine-tune 4-week batches (Section 5)
    replay         — Exp 5: replay buffer 5/10/20/50% (TBD Phase 1B)
    decay          — Exp 6: temporal decay weighting (TBD Phase 1B)
    per_filetype   — Exp 7: Win32/Win64/.NET breakdown (TBD Phase 1B)
    all            — run all available phases sequentially
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# So that runners can `import` top-level modules
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    PHASES, PHASE_ALL,
    PARQUET_DIR_DEFAULT_LINUX, PARQUET_DIR_DEFAULT_WINDOWS,
    SEEDS, PROTOTYPE_SEEDS, RUN_TAG,
)


def get_default_parquet_dir() -> str:
    """Auto-pick path by platform."""
    if os.name == "nt":
        return PARQUET_DIR_DEFAULT_WINDOWS
    return PARQUET_DIR_DEFAULT_LINUX


def dispatch(phase: str, seed: int, parquet_dir: str, output_root: str, prototype: bool):
    """Call the right runner for the given phase."""
    if phase == "baseline":
        from runners.run_baseline import run_baseline_seed
        return run_baseline_seed(seed, parquet_dir, output_root, prototype)
    if phase == "window_sweep":
        from runners.run_window_sweep import run_window_sweep_seed
        return run_window_sweep_seed(seed, parquet_dir, output_root, prototype)
    if phase == "continual":
        from runners.run_continual import run_continual_seed
        return run_continual_seed(seed, parquet_dir, output_root, prototype)
    if phase == "sliding_12w":
        from runners.run_sliding_12w import run_sliding_12w_seed
        return run_sliding_12w_seed(seed, parquet_dir, output_root, prototype)
    if phase == "replay":
        from runners.run_replay import run_replay_seed
        return run_replay_seed(seed, parquet_dir, output_root, prototype)
    if phase == "decay":
        from runners.run_decay import run_decay_seed
        return run_decay_seed(seed, parquet_dir, output_root, prototype)
    if phase == "per_filetype":
        from runners.run_per_filetype import run_per_filetype_seed
        return run_per_filetype_seed(seed, parquet_dir, output_root, prototype)
    raise ValueError(f"Unknown phase: {phase}. Valid: {PHASES + [PHASE_ALL]}")


def main():
    ap = argparse.ArgumentParser(description=f"F11 pipeline (tag={RUN_TAG})")
    ap.add_argument("--seed", type=int, required=False,
                    help="Single seed to run. If omitted in --prototype mode, "
                         "uses config.PROTOTYPE_SEEDS sequentially.")
    ap.add_argument("--phase", type=str, default=PHASE_ALL,
                    choices=PHASES + [PHASE_ALL])
    ap.add_argument("--parquet_dir", type=str, default=None,
                    help=f"Default: {get_default_parquet_dir()} (auto by platform)")
    ap.add_argument("--output_root", type=str, default="results")
    ap.add_argument("--prototype", action="store_true",
                    help="Tiny subsample for smoke testing (~30 min)")
    ap.add_argument("--resume", action="store_true",
                    help="Skip seeds whose metrics.json already exists")
    args = ap.parse_args()

    parquet_dir = args.parquet_dir or get_default_parquet_dir()

    # Seed selection
    if args.seed is not None:
        seeds = [args.seed]
    elif args.prototype:
        seeds = PROTOTYPE_SEEDS
    else:
        print("[ERR] --seed required for non-prototype runs (use launch_seed.sh "
              "for multi-seed dispatch per project standard `feedback_manual_dispatch_pattern.md`)")
        sys.exit(1)

    # Phase selection
    if args.phase == PHASE_ALL:
        phases_to_run = PHASES  # all 7
    else:
        phases_to_run = [args.phase]

    print(f"[MAIN] tag={RUN_TAG} seeds={seeds} phases={phases_to_run} "
          f"parquet={parquet_dir} prototype={args.prototype}")

    for seed in seeds:
        for phase in phases_to_run:
            print(f"\n[MAIN] === phase={phase} seed={seed} ===")
            result = dispatch(phase, seed, parquet_dir, args.output_root, args.prototype)
            print(f"[MAIN] -> {result.get('status')}")


if __name__ == "__main__":
    main()
