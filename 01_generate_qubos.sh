#!/usr/bin/env bash
#set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs experiments

# -------------------- USER PARAMETERS --------------------
N_VALUES=(128 256 512 1024 2048)
INSTANCE_SEEDS=(42 43 44 45 46 47 48 49 50 51)
SOLVER="Advantage2_system4"
INITIAL_SEED_OFFSET=10000
UNIQUENESS_CHECK_INTERVAL=100
PYTHON_BIN="${PYTHON_BIN:-python}"
OVERWRITE="${OVERWRITE:-0}"
# ---------------------------------------------------------

safe_name() {
    printf '%s' "$1" | tr -cs '[:alnum:]_.-' '_'
}

SOLVER_SAFE="$(safe_name "$SOLVER")"

for N in "${N_VALUES[@]}"; do
    for INSTANCE_SEED in "${INSTANCE_SEEDS[@]}"; do
        INITIAL_SEED=$((INSTANCE_SEED + INITIAL_SEED_OFFSET))
        EXPERIMENT_ID="posiform_n${N}_seed${INSTANCE_SEED}_${SOLVER_SAFE}"
        OUTPUT_DIR="experiments/${EXPERIMENT_ID}/qubo"
        RESOLVED_CONFIG="${OUTPUT_DIR}/qubo_config.resolved.json"
        INSTANCE_FILE="${OUTPUT_DIR}/instance.json"

        if [[ -f "$INSTANCE_FILE" && "$OVERWRITE" != "1" ]]; then
            echo "[SKIP] $EXPERIMENT_ID already exists"
            continue
        fi

        mkdir -p "$OUTPUT_DIR"
        "$PYTHON_BIN" configs/render_config.py \
            --template configs/qubo_config.json \
            --output "$RESOLVED_CONFIG" \
            --set EXPERIMENT_ID="$EXPERIMENT_ID" \
            --set N="$N" \
            --set INSTANCE_SEED="$INSTANCE_SEED" \
            --set INITIAL_SEED="$INITIAL_SEED" \
            --set UNIQUENESS_CHECK_INTERVAL="$UNIQUENESS_CHECK_INTERVAL" \
            --set SOLVER="$SOLVER"

        echo "[RUN] generating $EXPERIMENT_ID"
        "$PYTHON_BIN" prepare_instance_local.py \
            --config "$RESOLVED_CONFIG" \
            2>&1 | tee "logs/${EXPERIMENT_ID}_qubo.log"
    done
done
