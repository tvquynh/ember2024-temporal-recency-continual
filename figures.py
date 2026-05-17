#!/usr/bin/env python3
"""figures.py -- Generate 5 publication figures from aggregated results.

Figures:
- fig_pipeline.pdf   -- experimental pipeline schematic (manuscript Fig 1)
- fig_temporal.pdf   -- temporal windowing bar chart (manuscript Fig 2)
- fig_continual.pdf  -- continual learning trajectory (manuscript Fig 3)
- fig_trees.pdf      -- boosting tree count over batches (manuscript Fig 4)
- fig_unified.pdf    -- Cohen's d heatmap across strategies (manuscript Fig 5)

Style: serif font, 300 DPI, single-column 3.5in width or double-column 7.0in.
Monochrome-friendly per memory `feedback_paper_style_minimalist.md` (subdued colors).

Usage:
    python figures.py --output_dir results/figures/
    python figures.py --results_root results/ --output_dir <manuscript_dir>/figures_new/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from config import (
    WINDOW_SIZES, OPTIMAL_WINDOW, SLIDING_START_WEEKS, SLIDING_WINDOW_SIZE,
    BATCH_WEEKS, N_BATCHES, REPLAY_FRACTIONS, DECAY_HALF_LIVES,
    PATHS, FIG_DPI, FIG_FONT_FAMILY,
)
from runners._common import atomic_read_json


# ── Style ────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 10,
    "font.family": FIG_FONT_FAMILY,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": FIG_DPI,
    "savefig.dpi": FIG_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Monochrome-friendly palette per memory rule
COLOR_BASELINE = "#7F7F7F"   # grey
COLOR_PROPOSED = "#1F77B4"   # blue
COLOR_OPTIMAL = "#D62728"    # red (only highlight)
COLOR_LIGHT = "#CCCCCC"


def _save(fig, output_dir: Path, name: str):
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        path = output_dir / f"{name}.{ext}"
        fig.savefig(path, format=ext)
        print(f"[FIG] {path}")
    plt.close(fig)


# ── Fig 1: Pipeline schematic ────────────────────────────────────────────────
def fig_pipeline(output_dir: Path):
    """Block diagram of experimental pipeline. Compact 2-row layout."""
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    boxes = [
        # (x, y, w, h, label)
        (0.2, 2.0, 1.6, 1.0, "EMBER2024\n(2.34M train)"),
        (2.2, 2.0, 1.6, 1.0, "Window\nFilter (w wks)"),
        (4.2, 2.0, 1.6, 1.0, "LightGBM\n(Baseline-B)"),
        (6.2, 2.0, 1.6, 1.0, "Test Set\n(540K)"),
        (8.2, 2.0, 1.6, 1.0, "Challenge\n(4.8K evasive)"),

        (0.2, 0.4, 1.6, 1.0, "Init 12-wk\npre-train"),
        (2.2, 0.4, 1.6, 1.0, "4-wk batch\n(continual)"),
        (4.2, 0.4, 1.6, 1.0, "warm_start\ninit_model"),
        (6.2, 0.4, 1.6, 1.0, "Eval per\nbatch"),
        (8.2, 0.4, 1.6, 1.0, "10 seeds\nWilcoxon"),
    ]
    for x, y, w, h, label in boxes:
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.06",
            linewidth=0.8, edgecolor="black", facecolor="white",
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=8.5)

    # Arrows row 1
    for x in [1.85, 3.85, 5.85, 7.85]:
        ax.annotate("", xy=(x + 0.3, 2.5), xytext=(x, 2.5),
                    arrowprops=dict(arrowstyle="->", lw=0.9))
    # Arrows row 2
    for x in [1.85, 3.85, 5.85, 7.85]:
        ax.annotate("", xy=(x + 0.3, 0.9), xytext=(x, 0.9),
                    arrowprops=dict(arrowstyle="->", lw=0.9))

    ax.text(0.5, 3.4, "Temporal Windowing", fontsize=10, fontweight="bold")
    ax.text(0.5, 1.75, "Continual Adaptation", fontsize=10, fontweight="bold")

    _save(fig, output_dir, "fig_pipeline")


# ── Fig 2: Temporal windowing ────────────────────────────────────────────────
def fig_temporal(output_dir: Path, results_root: Path):
    summary = atomic_read_json(results_root / PATHS.window_sweep / "summary.json")
    if summary is None:
        print("[FIG] skip fig_temporal -- no window_sweep summary")
        return

    windows = []
    means = []
    stds = []
    for w in WINDOW_SIZES:
        pw = summary["per_window"].get(str(w))
        if pw is None:
            continue
        m = pw["challenge_TPR@1"]
        windows.append(w)
        means.append(m["mean"] * 100 if m["mean"] is not None else 0)
        stds.append(m["std"] * 100 if m["std"] is not None else 0)

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    colors = [COLOR_OPTIMAL if w == OPTIMAL_WINDOW else COLOR_PROPOSED for w in windows]
    colors[-1] = COLOR_BASELINE  # 52w baseline grey
    bars = ax.bar([str(w) for w in windows], means, yerr=stds, capsize=4,
                   color=colors, edgecolor="black", linewidth=0.6)

    # Highlight optimal window with label
    for i, (w, m) in enumerate(zip(windows, means)):
        ax.text(i, m + stds[i] + 0.5, f"{m:.1f}%", ha="center", va="bottom", fontsize=9)

    # 52w baseline horizontal line
    if 52 in windows:
        bl = means[windows.index(52)]
        ax.axhline(bl, ls="--", color=COLOR_BASELINE, lw=0.8, alpha=0.6,
                   label=f"52w baseline = {bl:.1f}%")
        ax.legend(loc="lower right", frameon=False)

    ax.set_xlabel("Training window (weeks)")
    ax.set_ylabel("Challenge TPR @ 1% FPR (%)")
    ax.set_ylim(50, max(means) + max(stds) + 5)
    ax.grid(axis="y", ls=":", alpha=0.5)
    _save(fig, output_dir, "fig_temporal")


# ── Fig 3: Continual learning trajectory ─────────────────────────────────────
def fig_continual(output_dir: Path, results_root: Path):
    summary = atomic_read_json(results_root / PATHS.continual / "summary.json")
    if summary is None:
        print("[FIG] skip fig_continual -- no continual summary")
        return

    batches = [pb["batch"] for pb in summary["per_batch"]]
    cont_mean = [pb["continual_challenge_TPR@1"]["mean"] * 100 if pb["continual_challenge_TPR@1"]["mean"] else 0
                 for pb in summary["per_batch"]]
    cont_std = [pb["continual_challenge_TPR@1"]["std"] * 100 if pb["continual_challenge_TPR@1"]["std"] else 0
                for pb in summary["per_batch"]]
    retr_mean = [pb["retrain_challenge_TPR@1"]["mean"] * 100 if pb["retrain_challenge_TPR@1"]["mean"] else 0
                 for pb in summary["per_batch"]]
    retr_std = [pb["retrain_challenge_TPR@1"]["std"] * 100 if pb["retrain_challenge_TPR@1"]["std"] else 0
                for pb in summary["per_batch"]]

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    ax.errorbar(batches, cont_mean, yerr=cont_std, marker="o", color=COLOR_OPTIMAL,
                lw=1.2, capsize=3, label="Continual fine-tune (init_model)")
    ax.errorbar(batches, retr_mean, yerr=retr_std, marker="s", color=COLOR_BASELINE,
                lw=1.2, capsize=3, label="Full retraining (each batch)")
    ax.set_xlabel("Batch index (4-week increments)")
    ax.set_ylabel("Challenge TPR @ 1% FPR (%)")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.5)
    _save(fig, output_dir, "fig_continual")


# ── Fig 4: Boosting tree count over batches ──────────────────────────────────
def fig_trees(output_dir: Path, results_root: Path):
    """Show n_trees grows linearly for continual (additive) vs constant for retrain."""
    summary = atomic_read_json(results_root / PATHS.continual / "summary.json")
    if summary is None:
        print("[FIG] skip fig_trees -- no continual summary")
        return
    from config import LGBM_BASELINE_B, CONTINUAL_N_ESTIMATORS_PER_BATCH
    n_init = LGBM_BASELINE_B["n_estimators"]
    n_per = CONTINUAL_N_ESTIMATORS_PER_BATCH

    batches = [pb["batch"] for pb in summary["per_batch"]]
    cont_trees = [n_init + n_per * b for b in batches]
    retr_trees = [n_init] * len(batches)

    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    ax.plot(batches, cont_trees, "o-", color=COLOR_OPTIMAL, lw=1.2,
            label=f"Continual: {n_init} + {n_per}×batch (additive)")
    ax.plot(batches, retr_trees, "s--", color=COLOR_BASELINE, lw=1.0,
            label=f"Retrain: constant {n_init}")
    ax.set_xlabel("Batch index")
    ax.set_ylabel("Total boosting trees")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(axis="y", ls=":", alpha=0.5)
    _save(fig, output_dir, "fig_trees")


# ── Fig 5: Unified Cohen's d heatmap ─────────────────────────────────────────
def fig_unified(output_dir: Path, results_root: Path):
    """Heatmap of Cohen's d effect sizes across all strategies vs baseline.

    Rows: strategies (window-12, sliding-w40-51, continual, replay-5%, decay-hl4)
    Col: TPR@1% on challenge.
    """
    rows = []  # (label, d_value)
    # window 12w vs 52w
    ws_stats = atomic_read_json(results_root / PATHS.window_sweep / "stats.json") or {}
    if "12" in ws_stats:
        rows.append(("Temporal w=12", ws_stats["12"]["cohens_d"]))
    if "8" in ws_stats:
        rows.append(("Temporal w=8", ws_stats["8"]["cohens_d"]))
    if "24" in ws_stats:
        rows.append(("Temporal w=24", ws_stats["24"]["cohens_d"]))

    # continual final vs retrain final
    ct_stats = atomic_read_json(results_root / PATHS.continual / "stats.json") or {}
    if "continual_vs_retrain_final_batch" in ct_stats:
        rows.append(("Continual (final batch)", ct_stats["continual_vs_retrain_final_batch"]["cohens_d"]))

    if not rows:
        print("[FIG] skip fig_unified -- no stats available")
        return

    labels = [r[0] for r in rows]
    d_vals = [r[1] for r in rows]

    fig, ax = plt.subplots(figsize=(5.0, max(2.0, 0.4 * len(rows) + 1)))
    arr = np.array(d_vals).reshape(-1, 1)
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-10, vmax=10, aspect="auto")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.set_xticks([0])
    ax.set_xticklabels(["Cohen's d\n(chal TPR@1%)"])
    for i, v in enumerate(d_vals):
        color = "white" if abs(v) > 5 else "black"
        ax.text(0, i, f"{v:.2f}", ha="center", va="center", color=color, fontsize=10)
    plt.colorbar(im, ax=ax, shrink=0.7, label="Effect size")
    _save(fig, output_dir, "fig_unified")


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    sys.path.insert(0, str(Path(__file__).parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="results")
    ap.add_argument("--output_dir", type=str, default="results/figures")
    args = ap.parse_args()

    rroot = Path(args.results_root)
    outdir = Path(args.output_dir)

    fig_pipeline(outdir)
    fig_temporal(outdir, rroot)
    fig_continual(outdir, rroot)
    fig_trees(outdir, rroot)
    fig_unified(outdir, rroot)
    print(f"\n[DONE] Figures -> {outdir}")


if __name__ == "__main__":
    main()
