# Less Data, More Tuning: Temporal Recency and Continual Fine-Tuning for Evasive Malware Detection on EMBER2024

**Target journal:** IEEE Access (Q1, IF 3.4, APC budget 2027)
**Paper ID:** F11 (manuscript `P5_P8_IEEE_Access`)
**Status:** Phase 1 scaffold (2026-05-16) — re-run with standard seeds pending

## Research question

How does the choice of training data temporal window, and the use of continual fine-tuning, affect evasive malware detection performance on EMBER2024?

Two complementary strategies:

1. **Temporal Windowing ("Less is More")** — Train LightGBM on only the most recent `w` weeks of the 52-week corpus, where `w ∈ {4, 8, 12, 16, 24, 36, 52}`. Test whether shorter, more recent windows can outperform the full-data baseline on the challenge set of 4,868 evasive PE files.

2. **Continual Adaptation** — Incrementally update a base LightGBM model on 4-week batches via `init_model` warm-start. Compare against three variants:
   - Full retraining (rebuild from scratch each batch)
   - Replay buffer (retain 5/10/20/50% of older data)
   - Temporal decay weighting (exponential half-life)

## Layout

```
p_f11_less_data_more_tuning/
├── README.md                 ← this file (reviewer-facing)
├── RUNBOOK.md                ← 9-section operational runbook
├── config.py                 ← frozen hyperparameters + standard SEEDS
├── ember_v3_schema.py        ← EMBER2024 v3 feature schema (2568 dims, CATEGORICAL_FEATURES)
├── ember2024_parquet_loader.py ← polars parquet reader + extract_features
├── data_loader.py            ← train/test/challenge loading, week filtering, mixed eval set
├── classifiers.py            ← LightGBM Baseline-B wrapper (Joyce KDD'25), warm-start support
├── stats.py                  ← Wilcoxon signed-rank + Cohen's d + 95% CI
├── aggregate.py              ← per-run JSON → summary.json + LaTeX/CSV tables
├── figures.py                ← 5 publication figures regen
├── main.py                   ← entry: `python main.py --phase <p> --seed <s> ...`
├── launch_seed.sh            ← per `feedback_manual_dispatch_pattern.md`
├── paper_status.sh           ← seeds DONE/RUNNING/FAILED/PENDING
├── requirements.txt          ← deps (uses /home/apps/venv on node11/node64)
├── runners/
│   ├── _common.py            ← atomic JSON, logging, resume helpers
│   ├── run_baseline.py       ← Exp 1: 52w full baseline
│   ├── run_window_sweep.py   ← Exp 2: 7 windows × 1 seed
│   ├── run_sliding_12w.py    ← Exp 3: 12w sliding position w00-11..w40-51
│   ├── run_continual.py      ← Exp 4: warm-start fine-tune 4-week batches
│   ├── run_replay.py         ← Exp 5: replay buffer 5/10/20/50%
│   ├── run_decay.py          ← Exp 6: temporal decay half-life 4/8/12/26
│   └── run_per_filetype.py   ← Exp 7: Win32/Win64/.NET breakdown
└── tests/
    ├── test_smoke.py         ← pytest <2 min (schema + filter + warm-start mini)
    ├── test_seeds.py         ← assert SEEDS == project standard
    └── test_baseline_b.py    ← assert Baseline-B params match Joyce KDD'25
```

## Dependencies

```
python>=3.10
numpy
scipy
scikit-learn
polars
lightgbm>=4.6  (CPU only — GPU CUDA wheel 4.6.0.99 BROKEN per project memory)
matplotlib     (figures only)
pytest         (tests only)
```

**No GPU.** All runs are CPU, `n_jobs=-1` saturates the 60-core node.

## Data layout (server)

```
/home/apps/parquet_clean-week/
    ember2024_train.parquet       (2.34 M rows, 2568 feature cols + 19 meta cols including week_id)
    ember2024_test.parquet        (540 K rows)
    ember2024_challenge.parquet   (4,868 evasive PE)
```

Local Windows dev path: `E:/project_data/parquet_clean-week/`

`week_id ∈ {0, 1, ..., 51}` for train; test uses `week_id ∈ {52, ..., 63}`.

## Quick start

```bash
# 0. Smoke tests (<2 min, no data)
pytest tests/ -q

# 1. Prototype run (~30 min on node11; 2 seeds × 3 windows)
python main.py --prototype

# 2. Single seed full run (~6 h on node11; all phases)
python main.py --seed 42 --phase all

# 3. Single phase on single seed
python main.py --seed 42 --phase window_sweep

# 4. Manual dispatch (2-node parallel per project standard)
bash launch_seed.sh all 42 node11
bash launch_seed.sh all 2026 node64

# 5. Check status (NCS scheduler workflow)
bash paper_status.sh

# 6. Aggregate after all seeds done
python aggregate.py --output_root results/

# 7. Regenerate figures
python figures.py --output_dir results/figures/
```

## Reproducibility contract

- **10 fixed random seeds** (project standard): `[42, 123, 456, 789, 1011, 2026, 3141, 4242, 5555, 6789]` declared in `config.py`.
- **Baseline-B only** (Joyce et al. KDD'25 `lgbm_config.json` from github) per project memory `feedback_baseline_only_B.md`. Baseline-A NOT included.
- **Categorical features** `[2, 3, 4, 5, 6, 701, 702]` passed to `lgb.Dataset` per Joyce et al. (thrember/model.py).
- **Validation split** 10% stratified per Joyce et al.
- **CPU only**, no GPU (LightGBM CUDA wheel broken per `feedback_ieee_access_node11_only.md`).
- All hyperparameters frozen in `config.py`. `RUN_TAG` bumped if any change.
- Per-run JSON atomic writes via `runners/_common.py:atomic_write_json`. Resume safe via file-based lock convention (`feedback_manual_dispatch_pattern.md`).

## Paper claims this pipeline supports

| Claim (manuscript Section / Table) | Evidence file |
|---|---|
| Baseline 52w full: challenge TPR@1%FPR = 56.11% ± 1.50% | `results/baseline/summary.json` |
| 12w window optimal: challenge TPR@1%FPR = 67.57% ± 0.83% (+11.46pp, d=8.42, p=0.002) | `results/window_sweep/summary.json`, `stats.json` |
| Every w < 52 significantly outperforms baseline (Wilcoxon p=0.002 for all) | `results/window_sweep/stats.json` |
| Sliding 12w position: w40-51 (most recent) best | `results/sliding_12w/summary.json` |
| Continual fine-tuning: +15.38pp, d=9.65, p=0.002 | `results/continual/stats.json` |
| Replay buffer 5%: +9.90pp (intermediate) | `results/replay/summary.json` |
| Temporal decay hl=4: +10.49pp | `results/decay/summary.json` |
| Per-file-type breakdown: Win32/Win64/.NET shift | `results/per_filetype/summary.json` |

## Related publication

This work is methodologically distinct from but uses the same dataset as our threshold-sensitivity study currently under review at JISA:

> Trinh, V.-Q. et al. (2026). Cross-Classifier Sensitivity Analysis of VirusTotal Detection Thresholds on EMBER2024. *Under review, Journal of Information Security and Applications*. Repository: github.com/tvquynh/ember2024-p18-threshold-sensitivity

The two papers investigate orthogonal research questions (threshold tuning vs training window selection). Shared methodological elements (dataset description, baseline LightGBM hyperparameters, evaluation protocol) are paraphrased to avoid self-plagiarism. P18 is cited where appropriate.

## License / citation

Academic use tied to the IEEE Access submission. Citation BibTeX to follow once DOI is assigned (Zenodo + journal).
