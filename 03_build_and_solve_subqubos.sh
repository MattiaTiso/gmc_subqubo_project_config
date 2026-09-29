#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_ROOT"
mkdir -p logs

# -------------------- USER PARAMETERS --------------------
K_VALUES=(2 4 8)
NUM_READS=1000
ANNEALING_TIME=20
PYTHON_BIN="${PYTHON_BIN:-python}"
OVERWRITE_SUBQUBO="${OVERWRITE_SUBQUBO:-0}"
OVERWRITE_DWAVE="${OVERWRITE_DWAVE:-0}"
# ---------------------------------------------------------

mapfile -t INSTANCE_DIRS < <(find experiments -mindepth 1 -maxdepth 1 -type d | sort)

for EXPERIMENT_DIR in "${INSTANCE_DIRS[@]}"; do
    EXPERIMENT_ID="$(basename "$EXPERIMENT_DIR")"
    INSTANCE_JSON="${EXPERIMENT_DIR}/qubo/instance.json"

    [[ -f "$INSTANCE_JSON" ]] || continue

    for K in "${K_VALUES[@]}"; do
        CLUSTERS_FILE="${EXPERIMENT_DIR}/gmc/k${K}/clusters.json"
        if [[ ! -f "$CLUSTERS_FILE" ]]; then
            echo "[SKIP] missing clusters for $EXPERIMENT_ID k=$K"
            continue
        fi

        SUBQUBO_DIR="${EXPERIMENT_DIR}/subqubo/k${K}"
        DWAVE_DIR="${EXPERIMENT_DIR}/dwave/k${K}"
        RESOLVED_CONFIG="${SUBQUBO_DIR}/subqubo_config_k${K}.resolved.json"
        DECOMPOSITION_FILE="${SUBQUBO_DIR}/decomposition.json"
        DWAVE_RESULT_FILE="${DWAVE_DIR}/dwave_results.json"

        mkdir -p "$SUBQUBO_DIR" "$DWAVE_DIR"
        "$PYTHON_BIN" configs/render_config.py \
            --template configs/subqubo_config.json \
            --output "$RESOLVED_CONFIG" \
            --set EXPERIMENT_ID="$EXPERIMENT_ID" \
            --set K="$K" \
            --set NUM_READS="$NUM_READS" \
            --set ANNEALING_TIME="$ANNEALING_TIME"

        if [[ ! -f "$DECOMPOSITION_FILE" || "$OVERWRITE_SUBQUBO" == "1" ]]; then
            echo "[RUN] building sub-QUBOs for $EXPERIMENT_ID k=$K"
            "$PYTHON_BIN" build_subqubos_local.py \
                --config "$RESOLVED_CONFIG" \
                2>&1 | tee "logs/${EXPERIMENT_ID}_subqubo_k${K}.log"
        else
            echo "[SKIP] sub-QUBOs already built for $EXPERIMENT_ID k=$K"
        fi

        if [[ ! -f "$DWAVE_RESULT_FILE" || "$OVERWRITE_DWAVE" == "1" ]]; then
            echo "[RUN] solving sub-QUBOs on D-Wave for $EXPERIMENT_ID k=$K"
            "$PYTHON_BIN" solve_dwave.py \
                --config "$RESOLVED_CONFIG" \
                2>&1 | tee "logs/${EXPERIMENT_ID}_dwave_k${K}.log"
        else
            echo "[SKIP] D-Wave result already present for $EXPERIMENT_ID k=$K"
        fi
    done
done
