#!/usr/bin/env python3
"""aggregate.py — Aggregate per-seed JSON results into summary + stats per phase.

Reads `results/<phase>/seed_<S>/metrics.json` for all 10 seeds, computes mean ± std
per variant (window/position/batch/fraction/half_life/file_type), and produces:
- `results/<phase>/summary.json` — paired arrays per variant + descriptive stats
- `results/<phase>/stats.json` — Wilcoxon vs baseline + Cohen's d
- `results/<phase>/tables/<key>.csv` — flat CSV for manuscript

Usage:
    python aggregate.py --output_root results/
    python aggregate.py --output_root /srv/nfs/results/p_f11_less_data_more_tuning/
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from config import (
    SEEDS, PATHS, WINDOW_SIZES, SLIDING_START_WEEKS, SLIDING_WINDOW_SIZE,
    REPLAY_FRACTIONS, DECAY_HALF_LIVES, PE_FILE_TYPES, BATCH_WEEKS, N_BATCHES,
    PRIMARY_METRIC, PRIMARY_SPLIT,
)
from runners._common import atomic_read_json, atomic_write_json
from stats import compare_pair


# ── Helpers ──────────────────────────────────────────────────────────────────
def collect_seed_metrics(phase_dir: Path, expected_seeds: List[int]) -> Dict[int, dict]:
    """Read all per-seed metrics.json present. Missing seeds -> not included."""
    out = {}
    for s in expected_seeds:
        m = atomic_read_json(phase_dir / f"seed_{s:04d}" / "metrics.json")
        if m is not None:
            out[s] = m
    return out


def summarize_metric(values: List[float]) -> dict:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": int(len(arr)),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ── Phase: baseline ──────────────────────────────────────────────────────────
def aggregate_baseline(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.baseline
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None
    # Single config per seed
    test_tpr1 = [by_seed[s]["test"]["TPR@1.0%FPR"] for s in by_seed]
    chal_tpr1 = [by_seed[s]["challenge"]["TPR@1.0%FPR"] for s in by_seed]
    chal_roc = [by_seed[s]["challenge"]["ROC-AUC"] for s in by_seed]
    chal_tpr01 = [by_seed[s]["challenge"]["TPR@0.1%FPR"] for s in by_seed]
    summary = {
        "phase": "baseline",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "test_TPR@1": summarize_metric(test_tpr1),
        "challenge_TPR@1": summarize_metric(chal_tpr1),
        "challenge_ROC-AUC": summarize_metric(chal_roc),
        "challenge_TPR@0.1": summarize_metric(chal_tpr01),
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    print(f"[AGG] baseline: n={len(by_seed)} chal_TPR@1={summary['challenge_TPR@1']['mean']:.4f}")
    return summary


# ── Phase: window_sweep ──────────────────────────────────────────────────────
def aggregate_window_sweep(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.window_sweep
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None
    per_window = {}
    for w in WINDOW_SIZES:
        wstr = str(w)
        vals_test = []
        vals_chal = []
        vals_chal_roc = []
        for s in by_seed:
            entry = by_seed[s]["per_window"].get(wstr)
            if entry is None:
                continue
            vals_test.append(entry["test"]["TPR@1.0%FPR"])
            vals_chal.append(entry["challenge"]["TPR@1.0%FPR"])
            vals_chal_roc.append(entry["challenge"]["ROC-AUC"])
        per_window[wstr] = {
            "window_weeks": w,
            "test_TPR@1": summarize_metric(vals_test),
            "challenge_TPR@1": summarize_metric(vals_chal),
            "challenge_ROC-AUC": summarize_metric(vals_chal_roc),
            "values_challenge_TPR@1": vals_chal,  # paired array for stats
        }

    # Pairwise stats vs 52w
    stats_out = {}
    if str(52) in per_window:
        base_vals = per_window[str(52)]["values_challenge_TPR@1"]
        for w in WINDOW_SIZES:
            if w == 52:
                continue
            prop_vals = per_window[str(w)]["values_challenge_TPR@1"]
            if len(base_vals) != len(prop_vals) or len(base_vals) < 2:
                continue
            stats_out[str(w)] = compare_pair(base_vals, prop_vals, metric_name=PRIMARY_METRIC)

    summary = {
        "phase": "window_sweep",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "per_window": {k: {kk: vv for kk, vv in v.items() if kk != "values_challenge_TPR@1"}
                       for k, v in per_window.items()},
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    atomic_write_json(phase_dir / "stats.json", stats_out)
    print(f"[AGG] window_sweep: n={len(by_seed)} optimal_12w_TPR@1="
          f"{per_window.get('12', {}).get('challenge_TPR@1', {}).get('mean')}")
    return summary


# ── Phase: sliding_12w ───────────────────────────────────────────────────────
def aggregate_sliding_12w(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.sliding_12w
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None
    per_position = {}
    for start_w in SLIDING_START_WEEKS:
        key = f"w{start_w:02d}-{start_w + SLIDING_WINDOW_SIZE - 1:02d}"
        vals_chal = []
        for s in by_seed:
            entry = by_seed[s]["per_position"].get(key)
            if entry is None:
                continue
            vals_chal.append(entry["challenge"]["TPR@1.0%FPR"])
        per_position[key] = {
            "start_week": start_w,
            "challenge_TPR@1": summarize_metric(vals_chal),
        }

    summary = {
        "phase": "sliding_12w",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "per_position": per_position,
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    print(f"[AGG] sliding_12w: n={len(by_seed)} n_positions={len(per_position)}")
    return summary


# ── Phase: continual ─────────────────────────────────────────────────────────
def aggregate_continual(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.continual
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None

    # Find max common n_batches across seeds
    n_batches_per_seed = [len(by_seed[s]["per_batch"]) - 1 for s in by_seed]  # excl batch 0
    n_common = min(n_batches_per_seed) if n_batches_per_seed else 0

    per_batch_agg = []
    final_continual = []  # last batch challenge TPR@1
    final_retrain = []
    for b_idx in range(n_common + 1):
        cont_chal_vals = []
        retr_chal_vals = []
        for s in by_seed:
            entry = by_seed[s]["per_batch"][b_idx]
            cont_chal_vals.append(entry["continual"]["challenge"]["TPR@1.0%FPR"])
            retr_chal_vals.append(entry["retrain"]["challenge"]["TPR@1.0%FPR"])
        per_batch_agg.append({
            "batch": b_idx,
            "continual_challenge_TPR@1": summarize_metric(cont_chal_vals),
            "retrain_challenge_TPR@1": summarize_metric(retr_chal_vals),
            "values_continual": cont_chal_vals,
            "values_retrain": retr_chal_vals,
        })
        if b_idx == n_common:
            final_continual = cont_chal_vals
            final_retrain = retr_chal_vals

    # Stats: continual_final vs retrain_final
    stats_out = {}
    if final_continual and final_retrain and len(final_continual) == len(final_retrain) >= 2:
        stats_out["continual_vs_retrain_final_batch"] = compare_pair(
            final_retrain, final_continual, metric_name=PRIMARY_METRIC
        )

    summary = {
        "phase": "continual",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "n_batches_common": n_common,
        "per_batch": [{k: vv for k, vv in v.items() if not k.startswith("values_")}
                      for v in per_batch_agg],
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    atomic_write_json(phase_dir / "stats.json", stats_out)
    print(f"[AGG] continual: n={len(by_seed)} batches={n_common} "
          f"final_continual={summary['per_batch'][-1]['continual_challenge_TPR@1']['mean'] if summary['per_batch'] else None}")
    return summary


# ── Phase: replay ────────────────────────────────────────────────────────────
def aggregate_replay(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.replay
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None
    per_fraction = {}
    for frac in REPLAY_FRACTIONS:
        fkey = f"{frac:.2f}"
        # final batch per seed
        final_vals = []
        for s in by_seed:
            by_frac = by_seed[s]["by_fraction"].get(fkey)
            if by_frac is None or not by_frac["per_batch"]:
                continue
            final_vals.append(by_frac["per_batch"][-1]["challenge"]["TPR@1.0%FPR"])
        per_fraction[fkey] = {
            "fraction": frac,
            "final_batch_challenge_TPR@1": summarize_metric(final_vals),
        }
    summary = {
        "phase": "replay",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "per_fraction": per_fraction,
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    print(f"[AGG] replay: n={len(by_seed)} n_fractions={len(per_fraction)}")
    return summary


# ── Phase: decay ─────────────────────────────────────────────────────────────
def aggregate_decay(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.decay
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None
    per_hl = {}
    for hl in DECAY_HALF_LIVES:
        hlk = str(hl)
        vals_chal = []
        for s in by_seed:
            entry = by_seed[s]["per_half_life"].get(hlk)
            if entry is None:
                continue
            vals_chal.append(entry["challenge"]["TPR@1.0%FPR"])
        per_hl[hlk] = {
            "half_life_weeks": hl,
            "challenge_TPR@1": summarize_metric(vals_chal),
        }
    summary = {
        "phase": "decay",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "per_half_life": per_hl,
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    print(f"[AGG] decay: n={len(by_seed)} n_hl={len(per_hl)}")
    return summary


# ── Phase: per_filetype ──────────────────────────────────────────────────────
def aggregate_per_filetype(output_root: Path) -> Optional[dict]:
    phase_dir = output_root / PATHS.per_filetype
    by_seed = collect_seed_metrics(phase_dir, SEEDS)
    if not by_seed:
        return None
    per_ft = {}
    for ft in PE_FILE_TYPES:
        vals_52 = []
        vals_12 = []
        for s in by_seed:
            entry = by_seed[s]["per_filetype"].get(ft)
            if entry is None:
                continue
            vals_52.append(entry["baseline_52w"]["challenge"]["TPR@1.0%FPR"])
            vals_12.append(entry["optimal_12w"]["challenge"]["TPR@1.0%FPR"])
        stats_pair = {}
        if len(vals_52) == len(vals_12) >= 2:
            stats_pair = compare_pair(vals_52, vals_12, metric_name=PRIMARY_METRIC)
        per_ft[ft] = {
            "file_type": ft,
            "baseline_52w_challenge_TPR@1": summarize_metric(vals_52),
            "optimal_12w_challenge_TPR@1": summarize_metric(vals_12),
            "stats": stats_pair,
        }
    summary = {
        "phase": "per_filetype",
        "n_seeds_found": len(by_seed),
        "seeds_present": sorted(by_seed.keys()),
        "per_filetype": per_ft,
    }
    atomic_write_json(phase_dir / "summary.json", summary)
    print(f"[AGG] per_filetype: n={len(by_seed)} n_ft={len(per_ft)}")
    return summary


# ── Master table for manuscript ──────────────────────────────────────────────
def emit_manuscript_table(output_root: Path, phase_summaries: Dict[str, dict]):
    """Emit master CSV with mean±std and Cohen's d per (variant, metric)."""
    tables_dir = output_root / PATHS.tables
    tables_dir.mkdir(parents=True, exist_ok=True)

    # Table 4 (window sweep)
    ws = phase_summaries.get("window_sweep")
    bl = phase_summaries.get("baseline")
    ws_stats_path = output_root / PATHS.window_sweep / "stats.json"
    ws_stats = atomic_read_json(ws_stats_path) or {}
    if ws and bl:
        with open(tables_dir / "table_4_window_sweep.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["window_w", "challenge_TPR@1_mean", "challenge_TPR@1_std",
                        "delta_pp_vs_52w", "wilcoxon_p", "cohens_d"])
            for ww in WINDOW_SIZES:
                pw = ws["per_window"].get(str(ww), {})
                m = pw.get("challenge_TPR@1", {})
                st = ws_stats.get(str(ww), {}) if ww != 52 else {}
                w.writerow([
                    ww,
                    m.get("mean"), m.get("std"),
                    st.get("delta_pp", "—") if ww != 52 else "—",
                    st.get("wilcoxon_p", "—") if ww != 52 else "—",
                    st.get("cohens_d", "—") if ww != 52 else "—",
                ])
        print(f"[TABLE] Table 4 -> {tables_dir / 'table_4_window_sweep.csv'}")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", type=str, default="results")
    args = ap.parse_args()
    out = Path(args.output_root)

    summaries = {}
    for name, fn in [
        ("baseline", aggregate_baseline),
        ("window_sweep", aggregate_window_sweep),
        ("sliding_12w", aggregate_sliding_12w),
        ("continual", aggregate_continual),
        ("replay", aggregate_replay),
        ("decay", aggregate_decay),
        ("per_filetype", aggregate_per_filetype),
    ]:
        try:
            s = fn(out)
            if s is not None:
                summaries[name] = s
        except Exception as e:
            print(f"[ERR] aggregate {name}: {e}")

    emit_manuscript_table(out, summaries)
    print(f"\n[DONE] {len(summaries)} phases aggregated.")


if __name__ == "__main__":
    main()
