#!/usr/bin/env bash
# launch_seed.sh — atomic per-seed dispatch on node11 / node64.
#
# Per memory `feedback_manual_dispatch_pattern.md`:
#   NCS = scheduler, em = worker. NCS hỏi status, em report; NCS approve, em dispatch.
#
# Usage:
#   bash launch_seed.sh <phase> <seed> <node>
#
# Examples:
#   bash launch_seed.sh baseline       42 node11
#   bash launch_seed.sh window_sweep  123 node64
#   bash launch_seed.sh continual    2026 node11
#   bash launch_seed.sh all          3141 node64
#
# Behavior:
#   - SSH to <node>, cd to /srv/nfs/code/papers/p_f11_less_data_more_tuning/
#   - nohup python main.py --phase <phase> --seed <seed> ... &
#   - Atomic lock via main.py's runners._common.RunLock (mkdir RUNNING.lock/)
#   - Status check via paper_status.sh
#
# This script does NOT use SLURM (per `feedback_single_node_no_slurm.md`).

set -u
PHASE="${1:?usage: $0 <phase> <seed> <node>}"
SEED="${2:?usage: $0 <phase> <seed> <node>}"
NODE="${3:?usage: $0 <phase> <seed> <node>}"

# Validate
case "$PHASE" in
    baseline|window_sweep|sliding_12w|continual|replay|decay|per_filetype|all) ;;
    *) echo "[ERR] Invalid phase: $PHASE" >&2; exit 1 ;;
esac
case "$NODE" in
    node11|node64|ml-lab01|mllab63) ;;
    *) echo "[ERR] Unsupported node: $NODE (expected node11|node64|mllab63)" >&2; exit 1 ;;
esac

REMOTE_DIR="/srv/nfs/code/papers/p_f11_less_data_more_tuning"
RESULTS_DIR="/srv/nfs/results/p_f11_less_data_more_tuning"
PARQUET_DIR="/home/apps/parquet_clean-week"
VENV_ACTIVATE="source /home/apps/venv/bin/activate"
LOG_FILE="${RESULTS_DIR}/${PHASE}/seed_${SEED}/launch.log"

CMD="${VENV_ACTIVATE} && cd ${REMOTE_DIR} && mkdir -p ${RESULTS_DIR}/${PHASE}/seed_${SEED} && nohup python -u main.py --phase ${PHASE} --seed ${SEED} --parquet_dir ${PARQUET_DIR} --output_root ${RESULTS_DIR} > ${LOG_FILE} 2>&1 &"

echo "[DISPATCH] ${NODE}: phase=${PHASE} seed=${SEED}"
echo "  cmd: ${CMD}"
ssh roota@"${NODE}" "${CMD}"
echo "[DISPATCH] submitted. Check status: bash paper_status.sh"
