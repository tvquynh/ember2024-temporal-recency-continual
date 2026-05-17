# F11 RUNBOOK — Less Data, More Tuning (IEEE Access)

Operational runbook for full pipeline execution. Reviewer-facing instructions are in `README.md`.

## 1. Pre-flight checklist

Run from `E:/phase3/scripts/papers/p_f11_less_data_more_tuning/`:

- [ ] **Pytest passes** locally: `pytest tests/ -q` (~30 s, all ✓)
- [ ] **SEEDS** match project standard: `python -c "from config import SEEDS; print(SEEDS)"` → `[42, 123, 456, 789, 1011, 2026, 3141, 4242, 5555, 6789]`
- [ ] **Baseline-B params** match Joyce KDD'25 (test_baseline_b in test_smoke.py)
- [ ] **CPU only** — verify `config.LGBM_BASELINE_B["device"] == "cpu"`
- [ ] **node11 + node64** accessible via SSH `ssh roota@node11 echo OK`, `ssh roota@node64 echo OK`
- [ ] **NFS mounts** healthy on both nodes: `/srv/nfs/code` + `/srv/nfs/results`
- [ ] **Code synced to NFS**: `rsync -av --delete E:/phase3/scripts/papers/p_f11_less_data_more_tuning/ roota@master:/srv/nfs/code/papers/p_f11_less_data_more_tuning/`
- [ ] **Data present**: `ssh roota@node11 ls /home/apps/parquet_clean-week/` (3 parquet files)
- [ ] **Venv active**: `ssh roota@node11 'source /home/apps/venv/bin/activate && python -c "import lightgbm; print(lightgbm.__version__)"'` → 4.6.x

## 2. Smoke test (~30 min, single node)

```bash
# On node11 (or local Windows for quick syntax check)
ssh roota@node11 'source /home/apps/venv/bin/activate && cd /srv/nfs/code/papers/p_f11_less_data_more_tuning/ && python main.py --prototype --seed 42 --phase baseline'
```

Expected: `results/baseline/seed_0042/metrics.json` created with non-trivial test/challenge metrics. Total runtime ~10-15 min.

Then verify the warm-start path:
```bash
python main.py --prototype --seed 42 --phase continual
```

If both smoke runs DONE, proceed to full Phase 2.

## 3. Full run dispatch (2-node parallel, ~30h wall clock)

Per memory `feedback_manual_dispatch_pattern.md` (NCS scheduler, em worker):

### Allocation:
- **node11 (10.10.26.11)**: seeds `[42, 123, 456, 789, 1011]` sequential
- **node64 (10.10.26.64)**: seeds `[2026, 3141, 4242, 5555, 6789]` sequential

Each seed runs full pipeline (`--phase all`) ≈ baseline + window_sweep + continual ≈ 6h.
5 seeds × 6h = ~30h per node (parallel → 30h total wall clock).

### Dispatch (NCS approves each):

```bash
# Wave 1
bash launch_seed.sh all   42 node11
bash launch_seed.sh all 2026 node64

# When wave 1 DONE (check via paper_status.sh), wave 2:
bash launch_seed.sh all  123 node11
bash launch_seed.sh all 3141 node64

# ... continuing through all 10 seeds
```

Em does NOT auto-dispatch — NCS approves each wave per `feedback_manual_dispatch_pattern.md`.

## 4. Monitoring

Per memory `feedback_cluster_shared_host_no_intervene.md`: em does NOT proactively monitor. NCS manually checks.

When NCS asks "status":
```bash
bash paper_status.sh
```

Output format:
```
phase           | seed   | status   | info
------------------------------------------------------------------------
baseline        | 42     | DONE     | 2026-05-17 09:34
baseline        | 123    | RUNNING  | {"host":"node11","pid":...,...}
window_sweep    | 2026   | PENDING  |
...
```

## 5. Verify (per seed)

```bash
# Confirm metrics.json well-formed
python -c "
import json
with open('results/baseline/seed_0042/metrics.json') as f:
    d = json.load(f)
print(f'baseline seed 42 challenge TPR@1%: {d[\"challenge\"][\"TPR@1.0%FPR\"]:.4f}')
"
```

Compare against manuscript baseline 56.11% ± 1.50%. Each seed should be within ~3pp of mean.

## 6. Aggregation + statistical analysis

When all 10 seeds × all phases DONE:

```bash
python aggregate.py --output_root results/
```

Outputs per phase: `results/<phase>/summary.json` + `results/<phase>/stats.json` with Wilcoxon + Cohen's d table.

### Red flags during analysis:
- Any seed challenge TPR@1% > 80% on baseline → suspect data leakage
- Cohen's d > 20 for any window → likely seed bug (variance collapse)
- Window 52 ≠ baseline (should be identical) → window filter bug
- Continual fine-tune TPR < initial → catastrophic forgetting (expected scenario, document it)

## 7. Hand-off (manuscript update)

After aggregation:

1. Update `publications/papers/All_8_Papers_IEEE_Access/All_8_Papers_IEEE_Access/P5_P8_IEEE_Access/main.tex` Table 4 + Table 5 with re-run numbers
2. Regenerate figures: `python figures.py --output_dir <manuscript_dir>/figures_v2/`
3. Re-compile PDF
4. 4-pass audit per memory `feedback_submit_ready_paper_workflow.md`
5. Sync to OneDrive per `feedback_onedrive_paper_archive_convention.md`

## 8. Backup

- Code: NFS `/srv/nfs/code/papers/p_f11_less_data_more_tuning/` (auto-replicated to all nodes)
- Results: NFS `/srv/nfs/results/p_f11_less_data_more_tuning/`
- Snapshot at submit-ready: `tar -czf p_f11_results_$(date +%Y%m%d).tar.gz results/`

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ModuleNotFoundError: ember2024_parquet_loader` | venv not active | `source /home/apps/venv/bin/activate` |
| `FileNotFoundError: .../ember2024_train.parquet` | wrong `--parquet_dir` | use `/home/apps/parquet_clean-week` on node11 |
| LightGBM "CUDA" error | accidentally using GPU device | check `config.LGBM_BASELINE_B["device"] == "cpu"` (memory `feedback_ieee_access_node11_only.md`) |
| `[LOCK] RUNNING.lock already exists` | previous run crashed | inspect `RUNNING.lock/info.txt` (host/pid). If stale, `rm -rf RUNNING.lock/` |
| Memory blow-up during window_sweep | loading full train 7 times | runner loads once + filters — verify by `htop` (one peak ~80GB) |
| TPR@1% values exactly 0 | `searchsorted` edge case w/ all-zero FPR | ensure mixed eval has >0 benign |
| Test passes locally but fails on node | python version mismatch | `python --version` on node should be 3.10.x |
| Continual model trees count not growing | warm-start failed | `test_continual_warmstart_appends_trees` in test_smoke.py should catch this |

## Phase 1 status (2026-05-16)

- ✅ Scaffold + 3 runners implemented (baseline, window_sweep, continual)
- ⏳ Runners pending (Phase 1B): sliding_12w, replay, decay, per_filetype
- ⏳ aggregate.py + figures.py: stub only, port from `replot_figures.py` in source
