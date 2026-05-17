#!/usr/bin/env bash
# paper_status.sh — print DONE/RUNNING/FAILED/PENDING per (phase, seed, node).
#
# Per memory `feedback_manual_dispatch_pattern.md`:
#   File-based status:
#     metrics.json present       → DONE
#     RUNNING.lock/ present      → RUNNING (read info.txt for host/pid/start)
#     FAILED.flag present        → FAILED
#     none of the above          → PENDING
#
# Run from any machine (Windows local OR node). Detects via NFS path.

set -u
RESULTS_DIR_LOCAL="results"
RESULTS_DIR_REMOTE="/srv/nfs/results/p_f11_less_data_more_tuning"

if [[ -d "$RESULTS_DIR_REMOTE" ]]; then
    RESULTS_DIR="$RESULTS_DIR_REMOTE"
elif [[ -d "$RESULTS_DIR_LOCAL" ]]; then
    RESULTS_DIR="$RESULTS_DIR_LOCAL"
else
    echo "[INFO] No results directory yet (neither $RESULTS_DIR_LOCAL nor $RESULTS_DIR_REMOTE)"
    exit 0
fi

SEEDS=(42 123 456 789 1011 2026 3141 4242 5555 6789)
PHASES=(baseline window_sweep sliding_12w continual replay decay per_filetype)

printf "%-15s | %-6s | %-8s | %s\n" "phase" "seed" "status" "info"
printf -- '%.0s-' {1..72}; echo

for phase in "${PHASES[@]}"; do
    for seed in "${SEEDS[@]}"; do
        seed_dir="${RESULTS_DIR}/${phase}/seed_$(printf '%04d' $seed)"
        if [[ -f "${seed_dir}/metrics.json" ]]; then
            status="DONE"
            info=$(date -r "${seed_dir}/metrics.json" '+%Y-%m-%d %H:%M' 2>/dev/null || echo "")
        elif [[ -d "${seed_dir}/RUNNING.lock" ]]; then
            status="RUNNING"
            info=$(cat "${seed_dir}/RUNNING.lock/info.txt" 2>/dev/null | head -c 80 || echo "")
        elif [[ -f "${seed_dir}/FAILED.flag" ]]; then
            status="FAILED"
            info=$(cat "${seed_dir}/FAILED.flag" 2>/dev/null | head -c 80 || echo "")
        else
            status="PENDING"
            info=""
        fi
        printf "%-15s | %-6d | %-8s | %s\n" "$phase" "$seed" "$status" "$info"
    done
done
